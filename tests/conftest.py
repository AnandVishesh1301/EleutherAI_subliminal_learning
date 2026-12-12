"""Test-session setup shared by every test under ``tests/``."""

import os

# Campaign plan modules map their A40 roots through the local paths YAML's optional
# `site:` section at import time (`config.load_site`). Tests must see the A40 layout on
# any machine, so the session runs with no site.
os.environ["SL_SITE_FILE"] = ""
