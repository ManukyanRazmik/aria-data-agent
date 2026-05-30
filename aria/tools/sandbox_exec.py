import os
import time
import logging
from typing import Dict, Any, Type
from pydantic import BaseModel, Field
import docker
from docker.errors import ImageNotFound, APIError

from aria.tools.base import AgentCommand

logger = logging.getLogger("aria.tools.sandbox_exec")


class PythonExecSchema(BaseModel):
    code: str = Field(
        description="The pure Python 3 code script to execute. Do not include markdown code block wraps."
    )


class IsolatedDockerCommand(AgentCommand):
    """
    Executes raw Python code inside an isolated, non-networked ephemeral Docker container.
    """

    def __init__(self, sandbox_dir: str = "./data/sandbox") -> None:
        super().__init__()
        self.sandbox_dir = os.path.abspath(sandbox_dir)
        os.makedirs(self.sandbox_dir, exist_ok=True)
        try:
            self.docker_client = docker.from_env()
        except Exception as exc:
            self.docker_client = None
            logger.warning(f"Docker is not available or daemon is not running: {exc}")

    @property
    def name(self) -> str:
        return "execute_code"

    @property
    def description(self) -> str:
        return (
            "Safely runs custom Python 3 code calculations inside an isolated sandbox container. "
            "The environment runs python:3.11-slim with NO internet access. "
            "Execution is capped at a strict 10-second timeout limit. "
            "Output stdout/stderr is returned."
        )

    @property
    def args_schema(self) -> Type[BaseModel]:
        return PythonExecSchema

    def execute(self, args: Dict[str, Any]) -> str:
        if not self.docker_client:
            return "[Error: Docker client is not initialized. Ensure Docker is installed and the daemon is running.]"

        code = args.get("code", "")
        if not code.strip():
            return "[Error: No Python code was provided for execution.]"

        # Ensure sandbox directory exists
        os.makedirs(self.sandbox_dir, exist_ok=True)

        # Generate a unique run directory inside our sandbox dir
        run_id = f"sandbox_{int(time.time() * 1000)}"
        run_dir = os.path.join(self.sandbox_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        script_path = os.path.join(run_dir, "script.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)

        container = None
        try:
            # Ensure Python base image exists, pulling if not found
            try:
                self.docker_client.images.get("python:3.11-slim")
            except ImageNotFound:
                logger.info("Pulling image python:3.11-slim...")
                self.docker_client.images.pull("python", tag="3.11-slim")

            # Host directory volume configuration (mount run directory as read-only)
            volumes = {run_dir: {"bind": "/app", "mode": "ro"}}

            # Create container with strict resource constraints and disabled networking
            container = self.docker_client.containers.create(
                image="python:3.11-slim",
                command="python /app/script.py",
                network_mode="none",
                volumes=volumes,
                mem_limit="128m",
                nano_cpus=1000000000,
                stdout=True,
                stderr=True,
                detach=True,
            )

            container.start()

            # Monitor status with a 10-second timeout limit
            timeout = 10
            start_time = time.time()
            while True:
                container.reload()
                status = container.status
                if status == "exited":
                    break
                if time.time() - start_time > timeout:
                    container.kill()
                    return f"[Error: Sandbox execution exceeded the strict {timeout}-second timeout limit and was terminated.]"
                time.sleep(0.2)

            # Fetch and decode standard output / standard error
            logs_bytes = container.logs(stdout=True, stderr=True)
            logs = logs_bytes.decode("utf-8", errors="replace")

            exit_code = container.attrs["State"]["ExitCode"]
            if exit_code != 0:
                return f"[Execution Failed (Exit Code {exit_code})]\n--- Container Logs ---\n{logs}"

            return (
                logs
                if logs.strip()
                else "[Code executed successfully with empty stdout]"
            )

        except APIError as exc:
            return f"[Error: Docker API execution failed: {exc}]"
        except Exception as exc:
            return f"[Error: Failed to run sandbox execution: {exc}]"
        finally:
            # Clean up the container
            if container:
                try:
                    container.remove(force=True)
                except Exception:
                    pass
            # Clean up temporary execution files and folders
            try:
                if os.path.exists(script_path):
                    os.remove(script_path)
                if os.path.exists(run_dir):
                    os.rmdir(run_dir)
            except Exception as exc:
                logger.warning(f"Failed to clean up sandbox files: {exc}")
