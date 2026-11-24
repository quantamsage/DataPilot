"""Password hashing helpers."""

import bcrypt

# bcrypt only uses the first 72 bytes of a password; we reject longer ones at
# validation time so users are never silently truncated.
MAX_PASSWORD_BYTES = 72


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


# Used to keep login timing similar whether or not the email exists.
DUMMY_PASSWORD_HASH = hash_password("dummy-password-for-timing")
