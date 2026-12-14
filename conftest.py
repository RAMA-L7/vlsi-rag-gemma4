"""Pytest configuration for vlsi-rag-gemma4.

Registers custom marks used by the test suite.
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "live_server: marks a test that requires a running llama-server on port 8080. Skipped automatically when the server is unreachable."
    )
