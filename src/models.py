"""Data models for the input files"""

from pydantic import BaseModel


class PromptItem(BaseModel):
    """A single language request"""

    prompt: str


class TypeSpec(BaseModel):
    """Type of a parameter or return value"""

    type: str

class FunctionDefinition(BaseModel):
    """A function that LLM can choose"""

    name: str
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec

class FunctionCall(BaseModel):
    """The function call that answers a request"""
    
    prompt: str
    name: str
    parameters: dict[str, float | str | bool | int]
