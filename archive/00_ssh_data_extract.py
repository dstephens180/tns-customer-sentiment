import os, pandas as pd, pymysql
from sshtunnel import SSHTunnelForwarder
import boto3
from utils.aws_upload import upload_file_auto_sso
from utils.aws_credentials_manager import AWSCredentialsManager
from pathlib import Path
from dotenv import load_dotenv
import hashlib



load_dotenv(".env", override=True)

ssh_host, ssh_port = os.environ["SSH_HOST"], int(os.environ["SSH_PORT"])
ssh_user, ssh_pw   = os.environ["SSH_USER"], os.environ.get("SSH_PASSWORD")
ssh_pkey           = os.environ.get("SSH_PKEY") or None

sql_host, sql_port = os.environ["TRACK_HOST"], int(os.environ["TRACK_PORT"])
sql_user, sql_pw   = os.environ["TRACK_USER"], os.environ["TRACK_PASSWORD"]

REVIEWS_OUTPUT_CSV = "00_data/customer_reviews.csv"
S3_BUCKET  = os.getenv('AWS_BUCKET')
PROFILE    = os.getenv('AWS_PROFILE')



# ── 1 · discovery ──────────────────────────────────
def find_schemas(bind_port: int) -> list[str]:
    q = """
      SELECT DISTINCT t1.TABLE_SCHEMA
      FROM information_schema.tables t1
      WHERE t1.TABLE_NAME IN ('reviews', 'review', 'customer_reviews', 'guest_reviews', 'feedback');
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



# ── 2 · three queries, ordered by richness ─────────────────────────
Q_FULL = """
WITH am AS (
    SELECT ua.id AS unit_id, 
           GROUP_CONCAT(a.airbnb_type SEPARATOR ', ') AS amenities
    FROM   unit_amenities_view ua 
    JOIN   amenity a ON ua.amenity_id = a.id
    GROUP  BY ua.id
)

SELECT DATABASE()                 AS domain,
       u.id                       AS unit_id,
       u.node_id,
       u.unit_code,
       u.short_name,
       u.bedrooms,
       u.bathrooms_computed       AS bathrooms,
       u.max_occupancy            AS sleeps,
       COALESCE(u.latitude, un.latitude)     AS latitude,
       COALESCE(u.longitude, un.longitude)   AS longitude,
       am.amenities,
       u.notes,
       'entire_home'              AS room_type,
       NOW()                      AS last_refreshed_at
FROM   units u
LEFT JOIN am         ON am.unit_id = u.id
LEFT JOIN unit_nodes un ON u.node_id = un.id
WHERE  u.is_active = 1;
"""

Q_VIEW_MISSING = Q_FULL.replace("unit_amenities_view", "unit_amenities")
Q_BATH_MISSING = Q_VIEW_MISSING.replace("bathrooms_computed AS bathrooms,", "full_bathrooms AS bathrooms,")

QUERIES = [Q_FULL, Q_VIEW_MISSING, Q_BATH_MISSING]



# ── 3 · main pull ──────────────────────────────────────────────────
def pull_schema(bind_port: int, db: str) -> pd.DataFrame | None:
    try:
        conn = pymysql.connect(
            host="127.0.0.1", port=bind_port,
            user=sql_user, password=sql_pw,
            database=db, connect_timeout=25
        )
        for q in QUERIES:
            try:
                return pd.read_sql(q, conn)
            except pymysql.MySQLError as e:
                if e.args[0] in (1054, 1146):  # unknown col / table
                    continue                   # try next simpler query
                raise                          # real error
    except Exception as bad:
        print(f"WARNING  {db:<35} skipped — {bad}")
    finally:
        try: conn.close()
        except: pass
    return None



# ── 4 · run everything ─────────────────────────────────────────────
dfs = []
with SSHTunnelForwarder(
    (ssh_host, ssh_port),
    ssh_username=ssh_user,
    ssh_password=ssh_pw,
    ssh_pkey=ssh_pkey,
    remote_bind_address=(sql_host, sql_port),
    set_keepalive=300
) as tun:
    schemas = find_schemas(tun.local_bind_port)
    print(f"-> scanning {len(schemas)} Track databases\n")

    for db in schemas:
        df = pull_schema(tun.local_bind_port, db)
        if df is not None and not df.empty:
            dfs.append(df)
            print(f"OK {db:<35} {len(df):5} rows")
        else:
            print(f"WARNING  {db:<35} no usable rows")

if dfs:
    final = pd.concat(dfs, ignore_index=True)
    final.to_csv(REVIEWS_OUTPUT_CSV, index=False)
    print(f"\nSUCCESS wrote {len(final):,} rows -> {REVIEWS_OUTPUT_CSV}")
else:
    print("BLOCKED nothing pulled from any schema.")

# ── 5 · data cleaning and anonymization ───────────────────────────────────────────
if dfs:
    # Remove demo data
    text_to_remove = 'demo'
    final_cleaned_df = final[~final['domain'].str.contains(text_to_remove, na=False)]

    # Create anonymized unique hash with domain, unit_id, node_id, and unit_code
    final_cleaned_df['anonymized_id'] = final_cleaned_df.apply(
        lambda row: hashlib.sha256(
            f"{row['domain']}_{row['unit_id']}_{row['node_id']}_{row['unit_code']}".encode()
        ).hexdigest()[:16], axis=1
    )

    final_cleaned_df.to_csv(REVIEWS_OUTPUT_CSV, index=False)

    # Refresh AWS credentials before upload to prevent expired token errors
    print("Refreshing AWS credentials before upload...")
    try:
        credentials_manager = AWSCredentialsManager()
        if credentials_manager.refresh_credentials():
            print("SUCCESS: AWS credentials refreshed successfully")
            # Reload environment variables after credential refresh
            load_dotenv(".env", override=True)
        else:
            print("WARNING: AWS credential refresh failed, continuing with existing credentials")
    except Exception as e:
        print(f"WARNING: Error refreshing AWS credentials: {e}, continuing with existing credentials")

    # Attempt to upload to S3, but don't fail the entire script if it doesn't work
    try:
        upload_file_auto_sso(
            Path(REVIEWS_OUTPUT_CSV),
            bucket=S3_BUCKET,
            profile=PROFILE
        )
        print("SUCCESS: File uploaded to S3 successfully")
    except Exception as e:
        print(f"WARNING: Failed to upload to S3: {e}")
        print("WARNING: Continuing with rest of pipeline despite S3 upload failure")
        print("INFO: The data file has been saved locally and can be uploaded manually if needed")

    print(f"-> Final dataset saved with {len(final_cleaned_df):,} rows to {REVIEWS_OUTPUT_CSV}")
else:
    print("ERROR: No data to process")


