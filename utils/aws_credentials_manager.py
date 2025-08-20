import os
import json
import subprocess
import boto3
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime


class AWSCredentialsManager:
    """
    Manages AWS credentials for the pipeline.
    Handles both SSO login and temporary credential extraction.
    """
    
    def __init__(self, profile_name: str = None):
        self.profile_name = profile_name or "Rented-DataScience-Developers-690724546331"
        self.env_file_path = Path("env.txt")
        
    def refresh_sso_login(self) -> bool:
        """
        Refresh AWS SSO login for the specified profile.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            print(f"🔑 Refreshing AWS SSO login for profile: {self.profile_name}")
            
            # Run aws sso login command with non-interactive flag for automation
            result = subprocess.run(
                ["aws", "sso", "login", "--profile", self.profile_name],
                capture_output=True,
                text=True,
                timeout=60,  # Reduced timeout for automation
                input="\n"  # Send enter key to avoid hanging
            )
            
            if result.returncode == 0:
                print("SUCCESS AWS SSO login successful")
                return True
            else:
                print(f"WARNING AWS SSO login failed, but continuing with cached credentials: {result.stderr}")
                # Try to continue anyway - credentials might still be cached
                return True
                
        except subprocess.TimeoutExpired:
            print("WARNING AWS SSO login timed out, but continuing with cached credentials")
            return True
        except Exception as e:
            print(f"WARNING Error during SSO login, but continuing: {e}")
            return True
    
    def get_credentials_from_session(self) -> dict:
        """
        Extract temporary credentials from the current AWS session.
        
        Returns:
            dict: Dictionary containing AWS credentials
        """
        try:
            # Use boto3 with the profile to get credentials
            session = boto3.Session(profile_name=self.profile_name)
            credentials = session.get_credentials()
            
            if credentials is None:
                raise Exception("No credentials found in session")
            
            # Get fresh credentials to ensure they're not expired
            credentials = credentials.get_frozen_credentials()
            
            return {
                'aws_access_key_id': credentials.access_key,
                'aws_secret_access_key': credentials.secret_key,
                'aws_session_token': credentials.token or ''
            }
            
        except Exception as e:
            print(f"ERROR Error getting credentials from session: {e}")
            return None
    
    def update_env_file(self, credentials: dict) -> bool:
        """
        Update the env.txt file with new AWS credentials.
        
        Args:
            credentials (dict): Dictionary containing AWS credentials
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not self.env_file_path.exists():
                print(f"ERROR Environment file not found: {self.env_file_path}")
                return False
            
            # Read current env file
            with open(self.env_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Update credentials in the lines
            updated_lines = []
            credentials_found = {
                'aws_access_key_id': False,
                'aws_secret_access_key': False,
                'aws_session_token': False
            }
            
            for line in lines:
                stripped_line = line.strip()
                if stripped_line.startswith('AWS_ACCESS_KEY_ID'):
                    updated_lines.append(f"AWS_ACCESS_KEY_ID={credentials['aws_access_key_id']}\n")
                    credentials_found['aws_access_key_id'] = True
                elif stripped_line.startswith('AWS_SECRET_ACCESS_KEY'):
                    updated_lines.append(f"AWS_SECRET_ACCESS_KEY={credentials['aws_secret_access_key']}\n")
                    credentials_found['aws_secret_access_key'] = True
                elif stripped_line.startswith('AWS_SESSION_TOKEN'):
                    updated_lines.append(f"AWS_SESSION_TOKEN={credentials['aws_session_token']}\n")
                    credentials_found['aws_session_token'] = True
                else:
                    updated_lines.append(line)
            
            # Add missing credentials at the end if they weren't found
            for cred_key, found in credentials_found.items():
                if not found:
                    env_key = cred_key.upper()
                    updated_lines.append(f"{env_key}={credentials[cred_key]}\n")
            
            # Write updated content back to file
            with open(self.env_file_path, 'w', encoding='utf-8') as f:
                f.writelines(updated_lines)
            
            print(f"SUCCESS Successfully updated {self.env_file_path} with new AWS credentials")
            return True
            
        except Exception as e:
            print(f"ERROR Error updating env file: {e}")
            return False
    
    def refresh_credentials(self) -> bool:
        """
        Main method to refresh AWS credentials.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print(f"🚀 Starting AWS credentials refresh for profile: {self.profile_name}")
        
        # Step 1: Try to refresh SSO login (but don't fail if it doesn't work)
        self.refresh_sso_login()
        
        # Step 2: Get credentials from session
        credentials = self.get_credentials_from_session()
        
        if not credentials:
            print("ERROR Failed to obtain AWS credentials")
            return False
        
        # Step 3: Update env.txt file
        if not self.update_env_file(credentials):
            return False
        
        print("SUCCESS AWS credentials successfully refreshed and updated!")
        return True
    
    def validate_credentials(self) -> bool:
        """
        Validate that the current credentials work.
        
        Returns:
            bool: True if credentials are valid, False otherwise
        """
        try:
            # Load environment variables
            load_dotenv(self.env_file_path, override=True)
            
            # Test credentials with a simple AWS call
            client = boto3.client(
                'sts',
                aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
                aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
                aws_session_token=os.getenv('AWS_SESSION_TOKEN')
            )
            
            response = client.get_caller_identity()
            print(f"SUCCESS Credentials valid for account: {response.get('Account')}")
            return True
            
        except Exception as e:
            print(f"ERROR Credential validation failed: {e}")
            return False


def main():
    """Main function for standalone usage."""
    manager = AWSCredentialsManager()
    
    if manager.refresh_credentials():
        if manager.validate_credentials():
            print("SUCCESS All done! AWS credentials are ready for use.")
        else:
            print("WARNING Credentials refreshed but validation failed.")
    else:
        print("FAILED Failed to refresh AWS credentials.")


if __name__ == "__main__":
    main()
    
    def get_credentials_from_session(self) -> dict:
        """
        Extract temporary credentials from the current AWS session.
        
        Returns:
            dict: Dictionary containing AWS credentials
        """
        try:
            # Use boto3 with the profile to get credentials
            session = boto3.Session(profile_name=self.profile_name)
            credentials = session.get_credentials()
            
            if credentials is None:
                raise Exception("No credentials found in session")
            
            # Get fresh credentials to ensure they're not expired
            credentials = credentials.get_frozen_credentials()
            
            return {
                'aws_access_key_id': credentials.access_key,
                'aws_secret_access_key': credentials.secret_key,
                'aws_session_token': credentials.token
            }
            
        except Exception as e:
            print(f"ERROR Error getting credentials from session: {e}")
            # Try alternative method using AWS CLI directly
            return self.get_credentials_via_cli_export()
    
    def get_credentials_via_cli_export(self) -> dict:
        """
        Alternative method to get credentials using AWS CLI export.
        
        Returns:
            dict: Dictionary containing AWS credentials or None
        """
        try:
            print("🔄 Trying alternative credential extraction method...")
            
            # Use aws configure export-credentials if available
            result = subprocess.run(
                ["aws", "configure", "export-credentials", "--profile", self.profile_name, "--format", "env"],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                # Parse environment variables from output
                creds = {}
                for line in result.stdout.strip().split('\n'):
                    if '=' in line and not line.startswith('#'):
                        key, value = line.split('=', 1)
                        # Remove quotes if present
                        value = value.strip('"\'')
                        if key == 'AWS_ACCESS_KEY_ID':
                            creds['aws_access_key_id'] = value
                        elif key == 'AWS_SECRET_ACCESS_KEY':
                            creds['aws_secret_access_key'] = value
                        elif key == 'AWS_SESSION_TOKEN':
                            creds['aws_session_token'] = value
                
                if all(k in creds for k in ['aws_access_key_id', 'aws_secret_access_key']):
                    print("SUCCESS Successfully extracted credentials via CLI export")
                    return creds
                    
            # If that fails, try using STS get-session-token
            print("🔄 Trying STS assume role with web identity...")
            result = subprocess.run(
                ["aws", "sts", "get-caller-identity", "--profile", self.profile_name],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                # If we can call STS, try to get session token
                result = subprocess.run(
                    ["aws", "configure", "get", "aws_access_key_id", "--profile", self.profile_name],
                    capture_output=True,
                    text=True
                )
                
                # This approach may not work for SSO, but let's try extracting from cache
                return self.extract_from_sso_cache()
            
            return None
            
        except Exception as e:
            print(f"ERROR CLI export method failed: {e}")
            return None
    
    def extract_from_sso_cache(self) -> dict:
        """
        Extract credentials from AWS SSO cache files.
        
        Returns:
            dict: Dictionary containing AWS credentials or None
        """
        try:
            import json
            import os
            from pathlib import Path
            
            print("🔄 Searching AWS SSO cache for credentials...")
            
            # AWS SSO cache is typically in ~/.aws/sso/cache/
            sso_cache_dir = Path.home() / '.aws' / 'sso' / 'cache'
            
            if not sso_cache_dir.exists():
                print("ERROR AWS SSO cache directory not found")
                return None
            
            # Look for the most recent cache file
            cache_files = list(sso_cache_dir.glob('*.json'))
            if not cache_files:
                print("ERROR No AWS SSO cache files found")
                return None
            
            # Sort by modification time, most recent first
            cache_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            for cache_file in cache_files:
                try:
                    with open(cache_file, 'r') as f:
                        cache_data = json.load(f)
                    
                    # Check if this cache file has credentials
                    if all(key in cache_data for key in ['accessToken', 'expiresAt']):
                        # This is an access token, we need to find the credentials
                        continue
                    
                    if all(key in cache_data for key in ['AccessKeyId', 'SecretAccessKey']):
                        print("SUCCESS Found credentials in SSO cache")
                        return {
                            'aws_access_key_id': cache_data['AccessKeyId'],
                            'aws_secret_access_key': cache_data['SecretAccessKey'],
                            'aws_session_token': cache_data.get('SessionToken', '')
                        }
                        
                except (json.JSONDecodeError, KeyError):
                    continue
            
            print("ERROR No valid credentials found in SSO cache")
            return None
            
        except Exception as e:
            print(f"ERROR Error extracting from SSO cache: {e}")
            return None
    
    def get_credentials_from_cli_cache(self) -> dict:
        """
        Alternative method: Extract credentials from AWS CLI cache.
        
        Returns:
            dict: Dictionary containing AWS credentials
        """
        try:
            # Get credentials using AWS CLI
            result = subprocess.run(
                ["aws", "configure", "get", "aws_access_key_id", "--profile", self.profile_name],
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                # Try getting temporary credentials via STS
                result = subprocess.run(
                    ["aws", "sts", "get-caller-identity", "--profile", self.profile_name],
                    capture_output=True,
                    text=True
                )
                
                if result.returncode != 0:
                    raise Exception("Cannot access AWS credentials")
                
                # Get session token
                result = subprocess.run(
                    ["aws", "configure", "export-credentials", "--profile", self.profile_name, "--format", "env"],
                    capture_output=True,
                    text=True
                )
                
                if result.returncode == 0:
                    # Parse the environment format output
                    lines = result.stdout.strip().split('\n')
                    creds = {}
                    for line in lines:
                        if '=' in line:
                            key, value = line.split('=', 1)
                            if key == 'AWS_ACCESS_KEY_ID':
                                creds['aws_access_key_id'] = value
                            elif key == 'AWS_SECRET_ACCESS_KEY':
                                creds['aws_secret_access_key'] = value
                            elif key == 'AWS_SESSION_TOKEN':
                                creds['aws_session_token'] = value
                    return creds
            
            return None
            
        except Exception as e:
            print(f"ERROR Error getting credentials from CLI cache: {e}")
            return None
    
    def update_env_file(self, credentials: dict) -> bool:
        """
        Update the env.txt file with new AWS credentials.
        
        Args:
            credentials (dict): Dictionary containing AWS credentials
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not self.env_file_path.exists():
                print(f"ERROR Environment file not found: {self.env_file_path}")
                return False
            
            # Read current env file
            with open(self.env_file_path, 'r') as f:
                lines = f.readlines()
            
            # Update credentials in the lines
            updated_lines = []
            credentials_found = {
                'aws_access_key_id': False,
                'aws_secret_access_key': False,
                'aws_session_token': False
            }
            
            for line in lines:
                line = line.strip()
                if line.startswith('AWS_ACCESS_KEY_ID'):
                    updated_lines.append(f"AWS_ACCESS_KEY_ID={credentials['aws_access_key_id']}\n")
                    credentials_found['aws_access_key_id'] = True
                elif line.startswith('AWS_SECRET_ACCESS_KEY'):
                    updated_lines.append(f"AWS_SECRET_ACCESS_KEY={credentials['aws_secret_access_key']}\n")
                    credentials_found['aws_secret_access_key'] = True
                elif line.startswith('AWS_SESSION_TOKEN'):
                    updated_lines.append(f"AWS_SESSION_TOKEN={credentials['aws_session_token']}\n")
                    credentials_found['aws_session_token'] = True
                else:
                    updated_lines.append(line + '\n')
            
            # Add missing credentials at the end if they weren't found
            for cred_key, found in credentials_found.items():
                if not found:
                    env_key = cred_key.upper()
                    updated_lines.append(f"{env_key}={credentials[cred_key]}\n")
            
            # Write updated content back to file
            with open(self.env_file_path, 'w') as f:
                f.writelines(updated_lines)
            
            print(f"SUCCESS Successfully updated {self.env_file_path} with new AWS credentials")
            return True
            
        except Exception as e:
            print(f"ERROR Error updating env file: {e}")
            return False
    
    def refresh_credentials(self) -> bool:
        """
        Main method to refresh AWS credentials.
        
        Returns:
            bool: True if successful, False otherwise
        """
        print(f"Starting AWS credentials refresh for profile: {self.profile_name}")
        
        # Step 1: Try to refresh SSO login (but don't fail if it doesn't work)
        self.refresh_sso_login()
        
        # Step 2: Get credentials from session
        credentials = self.get_credentials_from_session()
        
        # Step 3: If session method fails, try CLI cache method
        if not credentials:
            credentials = self.get_credentials_from_cli_cache()
        
        if not credentials:
            print("ERROR Failed to obtain AWS credentials")
            return False
        
        # Step 4: Update env.txt file
        if not self.update_env_file(credentials):
            return False
        
        print("SUCCESS AWS credentials successfully refreshed and updated!")
        return True
    
    def validate_credentials(self) -> bool:
        """
        Validate that the current credentials work.
        
        Returns:
            bool: True if credentials are valid, False otherwise
        """
        try:
            # Load environment variables
            load_dotenv(self.env_file_path, override=True)
            
            # Test credentials with a simple AWS call
            client = boto3.client(
                'sts',
                aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
                aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
                aws_session_token=os.getenv('AWS_SESSION_TOKEN')
            )
            
            response = client.get_caller_identity()
            print(f"SUCCESS Credentials valid for account: {response.get('Account')}")
            return True
            
        except Exception as e:
            print(f"ERROR Credential validation failed: {e}")
            return False


def main():
    """Main function for standalone usage."""
    manager = AWSCredentialsManager()
    
    if manager.refresh_credentials():
        if manager.validate_credentials():
            print("SUCCESS All done! AWS credentials are ready for use.")
        else:
            print("WARNING Credentials refreshed but validation failed.")
    else:
        print("FAILED Failed to refresh AWS credentials.")


if __name__ == "__main__":
    main()