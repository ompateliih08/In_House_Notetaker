from jose import JWTError, jwt
from datetime import datetime, timedelta

SECRET_KEY = "9d0f40d241345576355caf06e0b361d4662113135ced5453173f5c3f50501f7e"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 600


def create_access_token(data: dict):
    to_encode = data.copy()

    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})

    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        print("PAYLOAD:", payload)
        return payload
    except JWTError as e:
        print("JWT ERROR:", str(e))  # 👈 VERY IMPORTANT
        return None