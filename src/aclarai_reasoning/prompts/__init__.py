"""Packaged legacy prompts. Only reading YAML requires the prompts extra."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import ModuleType
from typing import Any, Literal, overload

SUBJECT_PROMPTS = (
    "subject_summary_definition",
    "subject_summary_concept_blurb",
    "subject_summary_common_threads",
)
EVALUATION_PROMPTS = (
    "coverage_evaluation",
    "entailment_evaluation",
    "decontextualization_evaluation",
)
BUILTIN_PROMPTS = SUBJECT_PROMPTS + EVALUATION_PROMPTS


def prompt_resource(name: str) -> Traversable:
    """Return the packaged resource for inspection or installation by a host."""
    if name not in BUILTIN_PROMPTS:
        raise FileNotFoundError(f"Unknown reasoning prompt {name!r}")
    return files(__name__).joinpath(f"{name}.yaml")


def _yaml() -> ModuleType:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Install 'aclarai-reasoning[prompts]' or provide a prompt renderer"
        ) from exc
    return yaml


def read_prompt_data(resource: Traversable) -> dict[str, Any]:
    """Read a default file or a partial host override as a plain mapping."""
    yaml = _yaml()
    try:
        data = yaml.safe_load(resource.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in prompt {resource.name}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in prompt {resource.name}")
    return data


@dataclass
class PromptTemplate:
    """Prompt structure shared by standalone renderers and legacy host overrides."""

    role: str
    description: str
    template: str
    variables: dict[str, Any]
    system_prompt: str | None = None
    instructions: list | None = None
    output_format: str | None = None
    rules: list | None = None

    @classmethod
    def from_data(cls, name: str, data: dict[str, Any]) -> PromptTemplate:
        required = ("role", "description", "template", "variables")
        if missing := [field for field in required if field not in data]:
            raise ValueError(
                f"Template {name} missing required fields after merge: {missing}"
            )
        if not isinstance(data["template"], str) or not isinstance(
            data["variables"], dict
        ):
            raise ValueError(f"Template {name} needs text and a variable mapping")
        return cls(
            role=data["role"],
            description=data["description"],
            template=data["template"],
            variables=data["variables"],
            system_prompt=data.get("system_prompt"),
            instructions=data.get("instructions"),
            output_format=data.get("output_format"),
            rules=data.get("rules"),
        )

    def format(self, **values: Any) -> str:
        missing = [
            key
            for key, var in self.variables.items()
            if var.get("required", False) and key not in values
        ]
        if missing:
            raise ValueError(f"Missing required template variables: {missing}")
        try:
            return self.template.format(**values)
        except KeyError as exc:
            raise ValueError(
                f"Template formatting error - missing variable: {exc}"
            ) from exc

    def render(
        self, *, return_dict: bool = False, **values: Any
    ) -> str | dict[str, Any]:
        """Format the user message exactly once. Keep system instructions separate."""
        text = self.format(**values)
        if return_dict:
            return {**asdict(self), "template": text}
        return text


@overload
def load_prompt_template(
    template_name: str, *, return_dict: Literal[False] = False, **values: Any
) -> str: ...


@overload
def load_prompt_template(
    template_name: str, *, return_dict: Literal[True], **values: Any
) -> dict[str, Any]: ...


def load_prompt_template(
    template_name: str, *, return_dict: bool = False, **values: Any
) -> str | dict[str, Any]:
    """Load and format a packaged prompt without consulting any host configuration."""
    data = read_prompt_data(prompt_resource(template_name))
    return PromptTemplate.from_data(template_name, data).render(
        return_dict=return_dict, **values
    )
