"""Vercel Python function entry point (copied to web-dist/api/index.py by build_web.py --cloud).

The backend package is shipped as api/_lib (underscore: Vercel does not expose it as a route).
All configuration comes from Vercel environment variables; see rebuild/cloud/README.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _lib.app import create_cloud_app  # noqa: E402
from _lib.clerk_auth import ClerkAuth  # noqa: E402
from _lib.supabase_store import SupabaseStore  # noqa: E402

app = create_cloud_app(SupabaseStore(), ClerkAuth())
