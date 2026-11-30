"""Turn PlantVillage folder names into readable plant / condition names."""
import re


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip(" ,")


def parse_class(name: str) -> dict:
    plant, _, cond = name.partition("___")
    cond_clean = _clean(cond)
    return {
        "class_name": name,
        "plant": _clean(plant),
        "condition": cond_clean,
        "healthy": cond_clean.lower() == "healthy",
    }
