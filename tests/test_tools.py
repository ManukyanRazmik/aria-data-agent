import unittest
import logging

from aria.tools.base import ToolRegistry
from aria.tools.sandbox_exec import IsolatedDockerCommand
from aria.tools.web_search import WebSearchCommand

# Suppress verbose third-party loggers
logging.getLogger("docker").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)


class TestToolsSystem(unittest.TestCase):

    def setUp(self) -> None:
        self.registry = ToolRegistry()
        self.sandbox_tool = IsolatedDockerCommand()
        self.search_tool = WebSearchCommand(
            max_results=1
        )  # Fetch only 1 result for testing speed

        self.registry.register(self.sandbox_tool)
        self.registry.register(self.search_tool)

    def test_tool_registry_registration(self):
        """Test that tools are correctly registered and schema definitions compiled."""
        definitions = self.registry.get_tool_definitions()

        self.assertIn("execute_code", definitions)
        self.assertIn("web_search", definitions)

        self.assertEqual(
            definitions["execute_code"]["description"], self.sandbox_tool.description
        )
        self.assertEqual(
            definitions["web_search"]["description"], self.search_tool.description
        )

        # Verify schema structure
        self.assertIn("properties", definitions["execute_code"]["args_schema"])
        self.assertIn("code", definitions["execute_code"]["args_schema"]["properties"])

    def test_web_search_execution(self):
        """Test web search query and page text extraction."""
        query = "Python programming language wikipedia"
        result = self.registry.execute_command("web_search", {"query": query})

        self.assertNotIn("Error: Tool", result)
        if "Wikipedia" in result or "http" in result:
            self.assertTrue(len(result) > 0)
        else:
            # If search service is rate limited, it should return a clean error or no results message, not crash
            self.assertTrue("No search results" in result or "[Error" in result)

    def test_sandbox_exec_success(self):
        """Test running a python script inside the isolated Docker sandbox."""
        if not self.sandbox_tool.docker_client:
            self.skipTest(
                "Docker daemon is not running. Skipping sandboxed execution test."
            )

        code = "print('Hello ' + 'from ' + 'Sandbox!')"
        result = self.registry.execute_command("execute_code", {"code": code})

        self.assertNotIn("Error:", result)
        self.assertEqual(result.strip(), "Hello from Sandbox!")

    def test_sandbox_exec_timeout(self):
        """Test that scripts running longer than 10 seconds are terminated."""
        if not self.sandbox_tool.docker_client:
            self.skipTest(
                "Docker daemon is not running. Skipping sandbox timeout test."
            )

        code = "import time\ntime.sleep(15)\nprint('Done')"
        result = self.registry.execute_command("execute_code", {"code": code})

        self.assertIn("Error:", result)
        self.assertIn("timeout limit", result)


if __name__ == "__main__":
    unittest.main()
