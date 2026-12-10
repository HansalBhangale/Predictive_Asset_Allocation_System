"""Authentication routes: register, login, refresh (HttpOnly cookie), logout, me."""

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status

from api.schemas import AuthResponse, LoginRequest, RegisterRequest, UserOut
from api.security import (
    REFRESH_COOKIE_NAME,
    clear_refresh_cookie,
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_user,
    set_refresh_cookie,
)
from services.database import login_user, register_user
from services.database.auth import DB_UNAVAILABLE

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, response: Response):
    res = register_user(email=req.email, password=req.password, name=req.name)
    if not res.get("success"):
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
                if res.get("error") == DB_UNAVAILABLE
                else status.HTTP_400_BAD_REQUEST
            ),
            detail=res.get("error", "Registration failed"),
        )

    user_id = res["user_id"]
    email = req.email.strip().lower()
    name = req.name.strip()

    access = create_access_token(user_id, email, name)
    refresh = create_refresh_token(user_id, email, name)
    set_refresh_cookie(response, refresh)

    return AuthResponse(
        access_token=access,
        user=UserOut(user_id=user_id, email=email, name=name),
    )


@router.post("/login", response_model=AuthResponse)
def login(req: LoginRequest, response: Response):
    res = login_user(email=req.email, password=req.password)
    if not res.get("success"):
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
                if res.get("error") == DB_UNAVAILABLE
                else status.HTTP_401_UNAUTHORIZED
            ),
            detail=res.get("error", "Invalid credentials"),
        )

    access = create_access_token(res["user_id"], res["email"], res["name"])
    refresh = create_refresh_token(res["user_id"], res["email"], res["name"])
    set_refresh_cookie(response, refresh)

    return AuthResponse(
        access_token=access,
        user=UserOut(user_id=res["user_id"], email=res["email"], name=res["name"]),
    )


@router.post("/refresh", response_model=AuthResponse)
def refresh_token(
    response: Response,
    paas_refresh_token: str | None = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
):
    if not paas_refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing refresh token",
        )

    payload = decode_token(paas_refresh_token, expected_type="refresh")
    user_id, email, name = payload["sub"], payload.get("email", ""), payload.get("name", "")

    new_access = create_access_token(user_id, email, name)
    new_refresh = create_refresh_token(user_id, email, name)
    set_refresh_cookie(response, new_refresh)

    return AuthResponse(
        access_token=new_access,
        user=UserOut(user_id=user_id, email=email, name=name),
    )


@router.post("/logout")
def logout(response: Response):
    clear_refresh_cookie(response)
    return {"success": True}


@router.get("/me", response_model=UserOut)
def me(current_user: dict = Depends(get_current_user)):
    return UserOut(**current_user)