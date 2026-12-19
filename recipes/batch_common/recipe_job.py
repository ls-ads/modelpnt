"""For recipe tests: the job a recipe.ini becomes, as modelpnt writes it."""
import configparser
from pathlib import Path


def words(value):
    return [word.strip() for word in value.split(",") if word.strip()]


def fetch(parser):
    """The [fetch] section as modelpnt's summary gives it."""
    files = []
    for name, value in (parser["fetch"].items() if parser.has_section("fetch") else ()):
        repo, revision, path, *pins = value.split()
        kinds = dict(pin.split(":", 1) for pin in pins)
        files.append({"input": name, "repo": repo, "revision": revision, "path": path,
                      "sha256": kinds.get("sha256"), "blob": kinds.get("blob")})
    return sorted(files, key=lambda item: item["input"])


def many(batch):
    """The many-items form as modelpnt's summary gives it: the archive
    staged in place of the one input of its kind, and the archive of
    products. None for a recipe that states neither."""
    if "many_takes" not in batch:
        return None
    ports = dict(word.split() for word in words(batch["takes"]))
    (kind, file), (made, archive) = batch["many_takes"].split(), batch["many_product"].split()
    return {"takes": {"kind": kind, "file": file, "replaces": ports[kind]},
            "product": {"kind": made, "file": archive, "of": batch["product"].split()[1]}}


def job(recipe_dir, colab_id="c-test"):
    parser = configparser.ConfigParser(delimiters=("=",), comment_prefixes=(";", "#"), interpolation=None)
    parser.optionxform = str
    parser.read(Path(recipe_dir) / "recipe.ini", encoding="utf-8")
    head, batch = parser["recipe"], parser["batch"]
    pins = dict(parser["pins"]) if parser.has_section("pins") else {}
    params = dict(parser["params"]) if parser.has_section("params") else {}
    private = batch["output_use"] == "private-study"
    unverified = sorted(k for k, v in {**pins, **params}.items() if "UNVERIFIED" in v)
    return {
        "colab_id": colab_id, "entry": batch["entry"], "out_name": "PRIVATE-study" if private else "out",
        "inputs": words(batch["inputs"]), "output_use": batch["output_use"],
        "recipe": {
            "name": head["name"], "kind": "batch", "checkpoint": head["checkpoint"], "revision": head["revision"],
            "inputs": words(batch["inputs"]), "outputs": words(batch["outputs"]),
            "min_vram_gb": int(batch["min_vram_gb"]), "accelerators": words(batch["accelerators"]),
            "licence": batch["licence"], "licence_url": batch["licence_url"],
            "output_use": batch["output_use"], "restriction": batch.get("restriction", ""),
            "produces": batch.get("produces", "object-mesh"), "gated": words(batch["gated"]),
            "pins": pins, "params": params, "fetch": fetch(parser), "unverified": unverified,
            "shared_from": batch.get("shared_from"),
            "many": many(batch),
        },
    }
