from abc import ABC, abstractmethod
from typing import Dict, Any, Type, Optional
from pydantic import BaseModel, ValidationError


class AgentCommand(ABC):
    """
    Abstract Base Class for all AI Agent tools following the Command Pattern.
    """

    def __init__(self) -> None:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """The unique name of the command."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Detailed description of what the command does, used by LLM prompts."""
        pass

    @property
    @abstractmethod
    def args_schema(self) -> Type[BaseModel]:
        """Pydantic model describing the arguments expected by this command."""
        pass

    @abstractmethod
    def execute(self, args: Dict[str, Any]) -> str:
        """
        Executes the command logic.
        Args:
            args: Dictionary of validated arguments.
        Returns:
            A string response summarizing the result.
        """
        pass

    def validate_and_execute(self, raw_args: Dict[str, Any]) -> str:
        """
        Validates raw dictionary arguments against the Pydantic schema
        and executes the command.
        """
        try:
            validated = self.args_schema.model_validate(raw_args)
            return self.execute(validated.model_dump())
        except ValidationError as exc:
            return f"[Error: Argument validation failed for tool '{self.name}': {exc}]"
        except Exception as exc:
            return f"[Error: Execution failed in tool '{self.name}': {exc}]"


class ToolRegistry:
    """
    Central registry for storing and invoking registered commands.
    """

    def __init__(self) -> None:
        self._commands: Dict[str, AgentCommand] = {}

    def register(self, command: AgentCommand) -> None:
        """Registers a new command in the registry."""
        self._commands[command.name] = command

    def get_command(self, name: str) -> Optional[AgentCommand]:
        """Retrieves a command by its name."""
        return self._commands.get(name)

    def execute_command(self, name: str, raw_args: Dict[str, Any]) -> str:
        """
        Locates and executes a command with raw arguments.
        """
        cmd = self.get_command(name)
        if not cmd:
            return f"[Error: Tool '{name}' is not registered in the ToolRegistry.]"
        return cmd.validate_and_execute(raw_args)

    def get_tool_definitions(self) -> Dict[str, Any]:
        """
        Returns JSON-compatible tool definitions (name, description, args schema)
        for injection into LLM prompts.
        """
        definitions = {}
        for name, cmd in self._commands.items():
            definitions[name] = {
                "description": cmd.description,
                "args_schema": cmd.args_schema.model_json_schema(),
            }
        return definitions
