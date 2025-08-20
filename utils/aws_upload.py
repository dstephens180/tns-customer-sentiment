import os, subprocess, pathlib, boto3
from botocore.exceptions import (
    TokenRetrievalError,
    NoCredentialsError,
    PartialCredentialsError,
    ClientError,
)
from boto3.exceptions import S3UploadFailedError
from botocore.config import Config as BotoConfig
from boto3.s3.transfer import TransferConfig


# Global timeout configuration
timeout_config = BotoConfig(connect_timeout=60, read_timeout=300)



# ───────────────────────── helpers ───────────────────────── #
def _sso_login(profile: str) -> None:
    """Force a fresh SSO token for a given AWS CLI profile."""
    print(f"[SSO]  Refreshing SSO token for profile '{profile}' …")
    subprocess.run(
        ["aws", "sso", "login", "--profile", profile],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("[OK]  SSO token renewed")


def _make_s3_client(profile: str | None = None):
    """Return an S3 client, choosing the best credential source available."""
    # 1.  Explicit env-vars -> bypass everything else
    ak, sk, st = (
        os.getenv("AWS_ACCESS_KEY_ID"),
        os.getenv("AWS_SECRET_ACCESS_KEY"),
        os.getenv("AWS_SESSION_TOKEN"),
    )
    if ak and sk:
        return boto3.client(
            "s3",
            aws_access_key_id     = ak,
            aws_secret_access_key = sk,
            aws_session_token     = st,
            config                = timeout_config
        )

    # 2.  Named profile (may rely on SSO)
    if profile:
        return boto3.Session(profile_name=profile).client("s3", config=timeout_config)

    # 3.  Fallback to the default search chain
    return boto3.client("s3", config=timeout_config)



# ───────────────────────── public API ───────────────────────── #
def upload_file_auto_sso(
    local_path: pathlib.Path,
    bucket: str,
    key: str | None = None,
    profile: str | None = None,
) -> None:
    """
    Upload *local_path* -> s3://bucket/key
    
    - Uses env-vars first (works with STS tokens, no SSO needed)
    - Otherwise uses the given *profile* and auto-logs in once if the cached
      SSO token is stale.
    """
    if key is None:
        key = local_path.name

    s3 = _make_s3_client(profile)

    try:
        s3.upload_file(str(local_path), bucket, key)
        print(f"UPLOADED: {local_path} -> s3://{bucket}/{key}")

    except (TokenRetrievalError, S3UploadFailedError, ClientError) as e:
        # Check if this is an expired token error
        if isinstance(e, S3UploadFailedError) and "ExpiredToken" in str(e):
            print("AWS token expired, attempting to refresh...")
        elif isinstance(e, ClientError) and e.response['Error']['Code'] == 'ExpiredToken':
            print("AWS token expired, attempting to refresh...")
        elif isinstance(e, TokenRetrievalError):
            print("AWS SSO token expired, attempting to refresh...")
        else:
            raise  # Re-raise if not a token expiration issue
            
        if not profile:
            raise RuntimeError(
                "SSO token expired but no profile supplied.\n"
                "Either set AWS credentials via env-vars or pass "
                "upload_file_auto_sso(..., profile='my-sso')."
            )

        # Force a new SSO token, then retry once
        _sso_login(profile)
        _make_s3_client(profile).upload_file(str(local_path), bucket, key)
        print(f"UPLOADED: {local_path} -> s3://{bucket}/{key} (after SSO refresh)")

    except (NoCredentialsError, PartialCredentialsError) as e:
        raise RuntimeError(
            "No valid AWS credentials found.\n"
            "-> Set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (and optionally "
            "AWS_SESSION_TOKEN) **or** provide an SSO profile."
        ) from e




def upload_file_multipart(
    local_path: pathlib.Path,
    bucket: str,
    key: str | None = None,
    profile: str | None = None,
) -> None:
    if key is None:
        key = local_path.name

    s3 = _make_s3_client(profile)

    # >>> NEW: one TransferConfig object that forces multipart
    #  • multipart_threshold: any file > 8 MB switches to multipart
    #  • multipart_chunksize: each part is 20 MB
    #  • max_concurrency: up to 4 parts in flight (tweak as you like)
    mp_cfg = TransferConfig(
        multipart_threshold  = 8 * 1024 * 1024,     # 8 MB
        multipart_chunksize  = 20 * 1024 * 1024,    # 20 MB
        max_concurrency      = 4,
        use_threads          = True,
    )

    try:
        # >>> changed line — pass Config=mp_cfg
        s3.upload_file(str(local_path), bucket, key, Config=mp_cfg)
        print(f"[UPLOAD]Uploaded {local_path} -> s3://{bucket}/{key}  (multipart)")

    except TokenRetrievalError:
        if not profile:
            raise RuntimeError(
                "SSO token expired but no profile supplied.\n"
                "Either set AWS credentials via env-vars or pass "
                "upload_file_auto_sso(..., profile='my-sso')."
            )

        # Force a new SSO token, then retry once
        _sso_login(profile)
        _make_s3_client(profile).upload_file(str(local_path), bucket, key)
        print(f"[UPLOAD]️  Uploaded {local_path} -> s3://{bucket}/{key} (after SSO refresh)")

    except (NoCredentialsError, PartialCredentialsError) as e:
        raise RuntimeError(
            "No valid AWS credentials found.\n"
            "-> Set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (and optionally "
            "AWS_SESSION_TOKEN) **or** provide an SSO profile."
        ) from e
