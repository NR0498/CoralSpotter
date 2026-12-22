"""Clerk session-token verification for the CoralSpotter API (networkless, RS256).

Environment:
  CLERK_JWT_KEY              PEM public key (Clerk Dashboard -> API keys -> Show JWT public key). Required.
  CLERK_AUTHORIZED_PARTIES   Comma-separated origins allowed in the token's `azp` claim
                             (e.g. https://coralspotter.vercel.app,http://localhost:8780). Required.
  CLERK_SECRET_KEY           Optional. Used only to look up a user's role when the session token has no
                             `role` claim (cached). Prefer adding the claim instead: Clerk Dashboard ->
                             Sessions -> Customize session token -> {"role": "{{user.public_metadata.role}}"}.

Roles: a user whose public metadata has role "reviewer" may review; every other signed-in user is a contributor.
"""
import os
import time
from dataclasses import dataclass

import httpx
import jwt
from fastapi import Header, HTTPException

ROLE_CACHE_SECONDS = 300
CLOCK_SKEW_SECONDS = 10


@dataclass(frozen=True)
class User:
    id: str
    role: str   # 'reviewer' or 'contributor'

    @property
    def is_reviewer(self):
        return self.role == 'reviewer'


class ClerkAuth:
    def __init__(self, jwt_key=None, authorized_parties=None, secret_key=None, http=None):
        self.jwt_key = (jwt_key or os.environ.get('CLERK_JWT_KEY', '')).replace('\\n', '\n').strip()
        parties = authorized_parties if authorized_parties is not None else os.environ.get('CLERK_AUTHORIZED_PARTIES', '')
        self.authorized_parties = {p.strip().rstrip('/') for p in (parties.split(',') if isinstance(parties, str) else parties) if p.strip()}
        self.secret_key = secret_key if secret_key is not None else os.environ.get('CLERK_SECRET_KEY')
        self.http = http or httpx.Client(timeout=10)
        self._roles = {}
        if not self.jwt_key:
            raise RuntimeError('CLERK_JWT_KEY is not set')
        if not self.authorized_parties:
            raise RuntimeError('CLERK_AUTHORIZED_PARTIES is not set; refusing to accept tokens from any origin')

    def verify(self, token):
        try:
            claims = jwt.decode(token, self.jwt_key, algorithms=['RS256'], leeway=CLOCK_SKEW_SECONDS,
                                options={'require': ['exp', 'nbf', 'sub', 'azp']})
        except jwt.PyJWTError as error:
            raise HTTPException(401, 'Invalid or expired session') from error
        if str(claims['azp']).rstrip('/') not in self.authorized_parties:
            raise HTTPException(401, 'Session issued for another origin')
        role = claims.get('role') or self._lookup_role(claims['sub'])
        return User(id=claims['sub'], role='reviewer' if role == 'reviewer' else 'contributor')

    def _lookup_role(self, user_id):
        if not self.secret_key:
            return None
        cached = self._roles.get(user_id)
        if cached and cached[1] > time.time():
            return cached[0]
        response = self.http.get(f'https://api.clerk.com/v1/users/{user_id}',
                                 headers={'Authorization': f'Bearer {self.secret_key}'})
        role = response.json().get('public_metadata', {}).get('role') if response.status_code == 200 else None
        self._roles[user_id] = (role, time.time() + ROLE_CACHE_SECONDS)
        return role

    # FastAPI dependencies -------------------------------------------------------------------------
    def current_user(self, authorization: str = Header(default='')):
        scheme, _, token = authorization.partition(' ')
        if scheme.lower() != 'bearer' or not token:
            raise HTTPException(401, 'Sign in to use this feature')
        return self.verify(token)

    def reviewer(self, authorization: str = Header(default='')):
        user = self.current_user(authorization)
        if not user.is_reviewer:
            raise HTTPException(403, 'Reviewer role required')
        return user
