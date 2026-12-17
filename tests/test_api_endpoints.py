"""Unit tests for API endpoint importability."""

import sys
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))


class TestAPIEndpoints:
    """Test API endpoint functionality."""

    def test_server_import(self):
        """Test that server can be imported."""
        import server

        assert server is not None

    def test_server_has_app_class(self):
        """Test that server defines the App class."""
        import server

        assert hasattr(server, "App")
