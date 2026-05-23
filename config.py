from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    """
    Application-wide settings registry using pydantic-settings.
    Loads configurations from environment variables or a .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Ollama Service Connection Settings
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="The root URL of the local Ollama API service."
    )
    
    # Target Model Identifiers
    primary_model: str = Field(
        default="llama3.1:8b",
        description="Core abstract reasoning and code generation model."
    )
    
    classifier_model: str = Field(
        default="mistral:7b",
        description="Model target for classification tasks."
    )
    
    # Request Defaults
    default_timeout: float = Field(
        default=30.0,
        description="Max timeout in seconds for API queries."
    )
    
    default_num_ctx: int = Field(
        default=16384,
        description="Context window size passed to Ollama."
    )

# Global settings instance
settings = Settings()
