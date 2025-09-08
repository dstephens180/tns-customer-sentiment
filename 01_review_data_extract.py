import os, pandas as pd, pymysql
from sshtunnel import SSHTunnelForwarder
import boto3
import importlib
import json
from utils.aws_upload import upload_file_auto_sso
from utils.aws_credentials_manager import AWSCredentialsManager
from pathlib import Path
from dotenv import load_dotenv
import hashlib
from datetime import datetime

load_dotenv(".env", override=True)

ssh_host, ssh_port = os.environ["SSH_HOST"], int(os.environ["SSH_PORT"])
ssh_user, ssh_pw   = os.environ["SSH_USER"], os.environ.get("SSH_PASSWORD")
ssh_pkey           = os.environ.get("SSH_PKEY") or None

sql_host, sql_port = os.environ["TRACK_HOST"], int(os.environ["TRACK_PORT"])
sql_user, sql_pw   = os.environ["TRACK_USER"], os.environ["TRACK_PASSWORD"]

REVIEWS_OUTPUT_CSV = "00_data/track_customer_reviews.csv"
NODES_OUTPUT_CSV = "00_data/track_node_details.csv"
S3_BUCKET  = os.getenv('AWS_BUCKET')
PROFILE    = os.getenv('AWS_PROFILE')



# ── 0 · incremental extraction helpers ──────────────────────────────────
def get_last_extraction_timestamp():
    """Get the latest created_at timestamp from existing data"""
    if not os.path.exists(REVIEWS_OUTPUT_CSV):
        print("No existing data file found - will extract all reviews")
        return None
    
    try:
        existing_df = pd.read_csv(REVIEWS_OUTPUT_CSV)
        if existing_df.empty or 'created_at' not in existing_df.columns:
            print("Existing file is empty or missing created_at column - will extract all reviews")
            return None
        
        # Get the latest timestamp
        latest_timestamp = existing_df['created_at'].max()
        print(f"Latest existing review timestamp: {latest_timestamp}")
        return latest_timestamp
    
    except Exception as e:
        print(f"Error reading existing file: {e} - will extract all reviews")
        return None

def get_extraction_stats():
    """Get statistics about the current dataset"""
    if not os.path.exists(REVIEWS_OUTPUT_CSV):
        return {"exists": False}
    
    try:
        df = pd.read_csv(REVIEWS_OUTPUT_CSV)
        stats = {
            "exists": True,
            "total_reviews": len(df),
            "date_range": None,
            "domains": df['domain'].nunique() if 'domain' in df.columns else 0,
            "oldest_review": None,
            "newest_review": None
        }
        
        if 'created_at' in df.columns:
            date_series = pd.to_datetime(df['created_at'], errors='coerce')
            valid_dates = date_series.dropna()
            if not valid_dates.empty:
                stats["oldest_review"] = valid_dates.min()
                stats["newest_review"] = valid_dates.max()
                stats["date_range"] = f"{stats['oldest_review']} to {stats['newest_review']}"
        
        return stats
    except Exception as e:
        return {"exists": True, "error": str(e)}

def backup_existing_data():
    """Create a backup of existing data before major operations"""
    if not os.path.exists(REVIEWS_OUTPUT_CSV):
        return None
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"00_data/track_customer_reviews_backup_{timestamp}.csv"
    
    try:
        import shutil
        shutil.copy2(REVIEWS_OUTPUT_CSV, backup_filename)
        print(f"Created backup: {backup_filename}")
        return backup_filename
    except Exception as e:
        print(f"Failed to create backup: {e}")
        return None

def create_incremental_query(last_timestamp=None):
    """Create query with optional timestamp filter for incremental extraction"""
    base_query = """
WITH ranked AS (
  SELECT
      cr.id AS review_id,
      cr.channel_reservation_review_id,
      crr.reservation_id,
      crr.unit_id,
      u.name AS name,
      u.node_id,
      cr.reviewer_id,
      cr.reviewer_role,
      cr.is_public,
      cr.public_review,
      cr.private_feedback,
      cr.submitted_at,
      cr.created_at,
      cr.updated_at,
      ROW_NUMBER() OVER (
        PARTITION BY crr.reservation_id
        ORDER BY (cr.submitted_at IS NULL), cr.submitted_at DESC, cr.created_at DESC
      ) AS rn
  FROM channel_reviews AS cr
  JOIN channel_reservation_reviews AS crr
    ON crr.id = cr.channel_reservation_review_id
  JOIN units AS u
    ON u.id = crr.unit_id
  WHERE (cr.public_review IS NOT NULL AND TRIM(cr.public_review) <> '')
     OR (cr.private_feedback IS NOT NULL AND TRIM(cr.private_feedback) <> '')"""
    
    # Add timestamp filter for incremental extraction
    if last_timestamp:
        base_query += f"""
     AND cr.created_at > '{last_timestamp}'"""
    
    base_query += """
),
-- collapse multiple rows per (review, category) just in case
ratings_prep AS (
  SELECT
      crrt.channel_review_id,
      crrt.category,
      MAX(crrt.rating) AS rating
  FROM channel_review_ratings AS crrt
  GROUP BY crrt.channel_review_id, crrt.category
),
-- transpose rows -> JSON object like {"Cleanliness":5,"Communication":4,...}
ratings_json AS (
  SELECT
      rp.channel_review_id,
      JSON_OBJECTAGG(rp.category, rp.rating) AS ratings_map
  FROM ratings_prep AS rp
  GROUP BY rp.channel_review_id
)
SELECT
	DATABASE() as domain,
    r.review_id,
    r.channel_reservation_review_id,
    r.reservation_id,
    r.unit_id,
    r.name,
    r.node_id,
    r.reviewer_id,
    r.reviewer_role,
    r.is_public,
    r.public_review,
    r.private_feedback,
    r.submitted_at,
    r.created_at,
    r.updated_at,
    rj.ratings_map  -- JSON: category -> rating
FROM ranked AS r
LEFT JOIN ratings_json AS rj
  ON rj.channel_review_id = r.review_id
WHERE r.rn = 1
ORDER BY (r.submitted_at IS NULL), r.submitted_at DESC, r.created_at DESC;
"""
    return base_query

def append_to_existing_data(new_df):
    """Append new reviews to existing data file, handling duplicates"""
    if new_df is None or new_df.empty:
        print("No new data to append")
        return None
    
    if not os.path.exists(REVIEWS_OUTPUT_CSV):
        print("No existing file - saving new data as initial dataset")
        new_df.to_csv(REVIEWS_OUTPUT_CSV, index=False)
        return new_df
    
    try:
        # Load existing data
        existing_df = pd.read_csv(REVIEWS_OUTPUT_CSV)
        print(f"Loaded {len(existing_df)} existing reviews")
        
        if existing_df.empty:
            print("Existing file is empty - saving new data")
            new_df.to_csv(REVIEWS_OUTPUT_CSV, index=False)
            return new_df
        
        # Create a unique identifier for deduplication
        def create_review_key(df):
            return df['domain'].astype(str) + '_' + df['review_id'].astype(str) + '_' + df['unit_id'].astype(str)
        
        existing_keys = set(create_review_key(existing_df))
        new_keys = create_review_key(new_df)
        
        # Filter out duplicates from new data
        duplicate_mask = new_keys.isin(existing_keys)
        duplicates_count = duplicate_mask.sum()
        new_unique_df = new_df[~duplicate_mask].copy()
        
        if duplicates_count > 0:
            print(f"Found {duplicates_count} duplicate reviews - skipping them")
        
        if new_unique_df.empty:
            print("No new unique reviews to add")
            return existing_df
        
        # Append new unique data
        combined_df = pd.concat([existing_df, new_unique_df], ignore_index=True)
        
        # Save combined data
        combined_df.to_csv(REVIEWS_OUTPUT_CSV, index=False)
        print(f"Appended {len(new_unique_df)} new reviews (total: {len(combined_df)})")
        
        return combined_df
        
    except Exception as e:
        print(f"Error appending data: {e}")
        # Fallback: save new data with timestamp suffix
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_filename = f"00_data/track_customer_reviews_backup_{timestamp}.csv"
        new_df.to_csv(backup_filename, index=False)
        print(f"Saved new data to backup file: {backup_filename}")
        return new_df



# ── 1 · discovery ──────────────────────────────────
def find_schemas(bind_port: int) -> list[str]:
    """Find database schemas that contain review tables"""
    q = """
      SELECT DISTINCT t1.TABLE_SCHEMA
      FROM information_schema.tables t1
      WHERE t1.TABLE_NAME IN ('channel_reviews', 'channel_reservation_reviews', 'channel_review_ratings', 'units', 'unit_nodes');
    """
    conn = pymysql.connect(
        host="127.0.0.1", 
        port=bind_port,
        user=sql_user, 
        password=sql_pw,
        database="information_schema",
        connect_timeout=10
    )
    cur = conn.cursor()
    cur.execute(q)
    schemas = [s.decode() if isinstance(s, (bytes, bytearray)) else s for (s,) in cur.fetchall()]
    conn.close()
    skip = {"information_schema", "performance_schema", "mysql", "sys"}
    return [s for s in schemas if s not in skip]



# ── 2 · main pull ──────────────────────────────────────────────────
def pull_schema(bind_port: int, db: str, last_timestamp=None) -> pd.DataFrame | None:
    """Extract review data from a specific database schema with optional timestamp filter"""
    try:
        conn = pymysql.connect(
            host="127.0.0.1", port=bind_port,
            user=sql_user, password=sql_pw,
            database=db, connect_timeout=25
        )
        
        # Create the query with optional timestamp filter
        query = create_incremental_query(last_timestamp)
        
        try:
            return pd.read_sql(query, conn)
        except pymysql.MySQLError as e:
            if e.args[0] in (1054, 1146):  # unknown col / table
                print(f"WARNING  {db:<35} missing required tables/columns")
                return None
            raise                          # real error
    except Exception as bad:
        print(f"WARNING  {db:<35} skipped — {bad}")
    finally:
        try: conn.close()
        except: pass
    return None


def pull_unit_nodes(bind_port: int, db: str) -> pd.DataFrame | None:
    """Extract unit_nodes data from a specific database schema"""
    try:
        conn = pymysql.connect(
            host="127.0.0.1", port=bind_port,
            user=sql_user, password=sql_pw,
            database=db, connect_timeout=25
        )
        
        query = """
        SELECT 
            DATABASE() as domain,
            id,
            name as node_name
        FROM unit_nodes
        ORDER BY id;
        """
        
        try:
            return pd.read_sql(query, conn)
        except pymysql.MySQLError as e:
            if e.args[0] in (1054, 1146):  # unknown col / table
                print(f"WARNING  {db:<35} missing unit_nodes table/columns")
                return None
            raise                          # real error
    except Exception as bad:
        print(f"WARNING  {db:<35} unit_nodes skipped — {bad}")
    finally:
        try: conn.close()
        except: pass
    return None



# ── 3 · run everything ─────────────────────────────────────────────
def extract_reviews(incremental=True):
    """Main function to extract customer reviews (all or incremental)"""
    
    # Determine if this is an incremental extraction
    last_timestamp = None
    if incremental:
        last_timestamp = get_last_extraction_timestamp()
        if last_timestamp:
            print(f"Performing incremental extraction from: {last_timestamp}")
        else:
            print("No existing data found - performing full extraction")
    else:
        print("Performing full extraction (incremental=False)")
    
    dfs = []
    node_dfs = []
    with SSHTunnelForwarder(
        (ssh_host, ssh_port),
        ssh_username=ssh_user,
        ssh_password=ssh_pw,
        ssh_pkey=ssh_pkey,
        remote_bind_address=(sql_host, sql_port),
        set_keepalive=300
    ) as tun:
        schemas = find_schemas(tun.local_bind_port)
        print(f"-> scanning {len(schemas)} databases for customer reviews and unit nodes\n")

        for db in schemas:
            # Extract reviews
            df = pull_schema(tun.local_bind_port, db, last_timestamp)
            if df is not None and not df.empty:
                dfs.append(df)
                print(f"OK {db:<35} {len(df):5} reviews")
            else:
                print(f"INFO {db:<35} no new reviews found")
            
            # Extract unit_nodes (always full extraction for lookup table)
            node_df = pull_unit_nodes(tun.local_bind_port, db)
            if node_df is not None and not node_df.empty:
                node_dfs.append(node_df)
                print(f"OK {db:<35} {len(node_df):5} unit_nodes")
            else:
                print(f"INFO {db:<35} no unit_nodes found")

    if dfs:
        new_reviews = pd.concat(dfs, ignore_index=True)
        print(f"\nExtracted {len(new_reviews):,} reviews from databases")
        
        # Create data directory if it doesn't exist
        os.makedirs("00_data", exist_ok=True)
        
        if incremental and last_timestamp:
            # Append to existing data
            final_df = append_to_existing_data(new_reviews)
            print(f"SUCCESS: Updated dataset with {len(new_reviews):,} new reviews")
        else:
            # Save as new dataset (first run or full extraction)
            new_reviews.to_csv(REVIEWS_OUTPUT_CSV, index=False)
            final_df = new_reviews
            print(f"SUCCESS: Saved {len(new_reviews):,} reviews -> {REVIEWS_OUTPUT_CSV}")
        
        # Process unit_nodes data (always replace as it's a lookup table)
        if node_dfs:
            all_nodes = pd.concat(node_dfs, ignore_index=True)
            # Remove duplicates based on domain and id
            all_nodes = all_nodes.drop_duplicates(subset=['domain', 'id'], keep='last')
            all_nodes.to_csv(NODES_OUTPUT_CSV, index=False)
            print(f"SUCCESS: Saved {len(all_nodes):,} unit_nodes -> {NODES_OUTPUT_CSV}")
        else:
            print("INFO: No unit_nodes data found")
        
        return final_df
    else:
        # Process unit_nodes data even if no reviews were found
        if node_dfs:
            all_nodes = pd.concat(node_dfs, ignore_index=True)
            # Remove duplicates based on domain and id
            all_nodes = all_nodes.drop_duplicates(subset=['domain', 'id'], keep='last')
            
            # Create data directory if it doesn't exist
            os.makedirs("00_data", exist_ok=True)
            all_nodes.to_csv(NODES_OUTPUT_CSV, index=False)
            print(f"SUCCESS: Saved {len(all_nodes):,} unit_nodes -> {NODES_OUTPUT_CSV}")
        
        if incremental and last_timestamp:
            print("INFO: No new reviews found since last extraction")
            # Return existing data if available
            if os.path.exists(REVIEWS_OUTPUT_CSV):
                existing_df = pd.read_csv(REVIEWS_OUTPUT_CSV)
                print(f"Returning existing dataset with {len(existing_df):,} reviews")
                return existing_df
        else:
            print("WARNING: No reviews found in any database schema")
        return None



# ── 5 · data cleaning and anonymization ───────────────────────────────────────────
def clean_and_anonymize_reviews(df):
    """Clean review data and create anonymized versions"""
    if df is None or df.empty:
        return None
        
    # Remove demo data
    text_to_remove = 'demo'
    df_cleaned = df[~df['domain'].str.contains(text_to_remove, na=False)]
    
    # Anonymize sensitive data
    df_cleaned = df_cleaned.copy()
    
    # Create anonymized review ID  
    df_cleaned['review_hash'] = df_cleaned.apply(
        lambda row: hashlib.sha256(
            f"{row['domain']}_{row['review_id']}_{row['unit_id']}".encode()
        ).hexdigest()[:16], axis=1
    )

    return df_cleaned



# ── 6 · upload to S3 ─────────────────────────────────────────────
def upload_to_s3(df, filename):
    """Upload processed review data to S3"""
    try:
        # Refresh AWS credentials before upload
        print("Refreshing AWS credentials before upload...")
        credentials_manager = AWSCredentialsManager()
        if credentials_manager.refresh_credentials():
            print("SUCCESS: AWS credentials refreshed successfully")
            load_dotenv(".env", override=True)
        else:
            print("WARNING: AWS credential refresh failed, continuing with existing credentials")
    except Exception as e:
        print(f"WARNING: Error refreshing AWS credentials: {e}")

    # Upload to S3
    try:
        upload_file_auto_sso(
            Path(filename),
            bucket=S3_BUCKET,
            profile=PROFILE
        )
        print(f"SUCCESS: {filename} uploaded to S3 successfully")
        return True
    except Exception as e:
        print(f"WARNING: Failed to upload {filename} to S3: {e}")
        print("INFO: The data file has been saved locally and can be uploaded manually if needed")
        return False



# ── 7 · main execution ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Customer Review Data Extraction ===")
    print(f"Starting extraction at {datetime.now()}")
    
    # Check for command line arguments
    import sys
    force_full_extraction = "--full" in sys.argv or "--force" in sys.argv
    show_stats_only = "--stats" in sys.argv
    create_backup = "--backup" in sys.argv
    
    # Show current dataset statistics if requested
    if show_stats_only:
        print("\n=== Current Dataset Statistics ===")
        stats = get_extraction_stats()
        if stats["exists"]:
            if "error" in stats:
                print(f"Error reading dataset: {stats['error']}")
            else:
                print(f"Total reviews: {stats['total_reviews']:,}")
                print(f"Domains: {stats['domains']}")
                if stats["date_range"]:
                    print(f"Date range: {stats['date_range']}")
                print(f"File location: {REVIEWS_OUTPUT_CSV}")
        else:
            print("No existing dataset found")
        exit()
    
    # Create backup if requested
    if create_backup:
        backup_file = backup_existing_data()
        if backup_file:
            print(f"Backup created: {backup_file}")
    
    # Determine extraction mode
    if force_full_extraction:
        print("Force full extraction requested (--full or --force flag detected)")
        if os.path.exists(REVIEWS_OUTPUT_CSV):
            print("WARNING: This will replace the existing dataset")
            backup_existing_data()  # Auto-backup for full extraction
        incremental = False
    else:
        print("Using incremental extraction (default)")
        incremental = True
        
        # Show current dataset info for incremental mode
        stats = get_extraction_stats()
        if stats["exists"] and "error" not in stats:
            print(f"Current dataset: {stats['total_reviews']:,} reviews")
            if stats["newest_review"]:
                print(f"Latest review: {stats['newest_review']}")
    
    print(f"\nCommand line options:")
    print(f"  --full or --force : Force full extraction (replace existing data)")
    print(f"  --stats          : Show dataset statistics only")
    print(f"  --backup         : Create backup before extraction")
    print()
    
    # Extract reviews from all databases (incremental by default)
    raw_reviews = extract_reviews(incremental=incremental)
    
    if raw_reviews is not None:
        print(f"\n=== Data Processing ===")
        print(f"Reviews in dataset: {len(raw_reviews):,}")
        
        # Clean and anonymize
        processed_reviews = clean_and_anonymize_reviews(raw_reviews)
        
        if processed_reviews is not None:
            # For incremental extraction, data is already saved by extract_reviews
            # For full extraction or first run, save the processed data
            if not incremental or not os.path.exists(REVIEWS_OUTPUT_CSV):
                processed_reviews.to_csv(REVIEWS_OUTPUT_CSV, index=False)
                print(f"Processed reviews saved: {len(processed_reviews):,}")
            
            # Upload to S3
            upload_to_s3(processed_reviews, REVIEWS_OUTPUT_CSV)
            
            # Upload unit_nodes file if it exists
            if os.path.exists(NODES_OUTPUT_CSV):
                upload_to_s3(None, NODES_OUTPUT_CSV)  # Pass None since we don't need the dataframe for upload
            
            
            # Create summary ----
            def extract_overall(val):
                try:
                    if pd.isna(val):
                        return None
                    data = json.loads(val)
                    # make keys lowercase so we handle 'overall' / 'value' case-insensitively
                    data_lower = {k.lower(): v for k, v in data.items()}
                    return float(data_lower.get("overall") or data_lower.get("value", 0))
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
                
            # Calculate average rating from the complete dataset
            ratings_series = processed_reviews["ratings_map"].apply(extract_overall)
            avg_rating = ratings_series.mean()
            
            print(f"\n=== Data Summary ===")
            print(f"Total reviews in dataset: {len(processed_reviews):,}")
            
            # Show date range if data exists
            if not processed_reviews.empty and 'submitted_at' in processed_reviews.columns:
                date_series = pd.to_datetime(processed_reviews['submitted_at'], errors='coerce')
                valid_dates = date_series.dropna()
                if not valid_dates.empty:
                    print(f"Date range: {valid_dates.min()} to {valid_dates.max()}")
                else:
                    print("Date range: No valid dates found")
            
            if not pd.isna(avg_rating):
                print(f"Average rating: {avg_rating:.2f}")
            
            # Review length stats (only for public reviews)
            public_reviews = processed_reviews['public_review'].dropna()
            if not public_reviews.empty:
                lengths = public_reviews.str.len()
                print(f"Review length stats:")
                print(f"  Min: {lengths.min()}")
                print(f"  Mean: {lengths.mean():.0f}")
                print(f"  Max: {lengths.max()}")
            
            # Show incremental extraction info
            if incremental:
                # Try to get info about new vs existing data
                existing_count = 0
                if os.path.exists(REVIEWS_OUTPUT_CSV):
                    try:
                        temp_df = pd.read_csv(REVIEWS_OUTPUT_CSV)
                        total_in_file = len(temp_df)
                        print(f"Total reviews in final dataset: {total_in_file:,}")
                    except:
                        pass
            
        else:
            print("ERROR: Failed to process reviews")
    else:
        if incremental:
            print("INFO: No new reviews found, but existing data may be available")
        else:
            print("ERROR: No reviews extracted from database")
    
    print(f"\nCompleted at {datetime.now()}")
