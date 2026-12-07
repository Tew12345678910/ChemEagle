"""Join printed scope rows and substituent assignments to a native RxnIM scaffold."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata

from openai import APIError
from rdkit import Chem, rdBase


_LABEL = r"[1-9]\d*[a-z]"
_SCOPE_HEADER = re.compile(r"^entry\s+(?P<reactants>.+?)\s+product\s+yield\s*of\s*" + _LABEL + r"\s*\(%\)$", re.I)
_SCOPE_ROW = re.compile(rf"([1-9]\d*)\s+({_LABEL})\s+({_LABEL})\s+({_LABEL})\s+(\d{{1,3}}(?:\.\d+)?)", re.I)
_ARYL = re.compile(r"(?:([1-6](?:,[1-6])*)-(.+)-)?C6H([1-5])")
_MOTIF = re.compile(r"(?:\((MeO)\)|((?:MeO|OMe|NO2|O2N|Cl|Br|F|CN|Me)))([2-5]?)")
_ACYL_THIRD = re.compile(r"C\(=O\)O\[3\*\]")
_ARYL_BRANCHES = {
    "Cl": "Cl", "Br": "Br", "F": "F", "CN": "C#N", "Me": "C", "MeO": "OC", "OMe": "OC",
    "NO2": "[N+](=O)[O-]", "O2N": "[N+](=O)[O-]",
}
_COORDINATES = ("x0", "top", "x1", "bottom")


def read_scope_legend_table(crop):
    """Read the adjacent native text grid and locate its single diagram image."""
    if len(crop.images) != 1:
        return None
    lines = crop.extract_text_lines(return_chars=False)
    headers = [index for index, line in enumerate(lines) if _SCOPE_HEADER.fullmatch(line["text"])]
    if len(headers) != 1:
        return None
    [index] = headers
    heading = lines[index]
    diagram = crop.images[0]
    if diagram["bottom"] > heading["top"]:
        return None
    rows = []
    for line in lines[index + 1:]:
        if not (entry := _SCOPE_ROW.fullmatch(line["text"])):
            break
        number, substrate, partner, product, outcome = entry.groups()
        if int(number) != len(rows) + 1 or not 0 < float(outcome) <= 100:
            return None
        rows.append({"entry": number, "reactants": [substrate.lower(), partner.lower()], "product": product.lower(),
                     "yield": outcome + "%", "quote": line["text"], "bbox": [line[key] for key in _COORDINATES]})
    tail = lines[index + 1 + len(rows):]
    if (len(rows) < 4 or len(tail) != 1 or not re.fullmatch(r"[a-z]?Isolated yields\.", tail[0]["text"], re.I)
            or len({row["product"] for row in rows}) != len(rows)):
        return None
    return {"header": heading["text"], "diagram_bbox": [diagram[key] for key in _COORDINATES], "rows": rows,
            "yield_basis_quote": tail[0]["text"]}


def legend_fragment(formula):
    """Convert a supported printed fragment while checking locants and stoichiometry."""
    text = unicodedata.normalize("NFKC", str(formula or "")).replace(" ", "").replace("−", "-")
    if text in {"OMe", "OBn"}:
        return {"OMe": "OC", "OBn": "OCc1ccccc1"}[text]
    if not (aryl := _ARYL.fullmatch(text)):
        return None
    if aryl[1] is None:
        return "c1ccccc1" if aryl[3] == "5" else None
    locants = [int(digit) for digit in aryl[1].split(",")]
    motif = _MOTIF.fullmatch(aryl[2])
    if (not motif or 1 in locants or len(set(locants)) != len(locants)
            or int(motif[3] or "1") != len(locants) or int(aryl[3]) != 5 - len(locants)):
        return None
    branch = _ARYL_BRANCHES[motif[1] or motif[2]]
    atoms = ["c1"] + [f"c({branch})" if number in locants else "c" for number in range(2, 7)]
    return "".join(atoms) + "1"


def native_legend_contract(table, templates):
    """Require matching sites on the two drawn reagents and their shared scaffold."""
    if not table or len(templates) != 1:
        return None
    [template] = templates
    reactants, products = template.get("reactants") or [], template.get("products") or []
    if len(reactants) != 2 or len(products) != 1:
        return None
    substrate, partner, product = (str(molecule.get("smiles") or "") for molecule in (*reactants, *products))
    if (not substrate.startswith("[3*]C(=O)") or substrate.count("*") != 1
            or partner.count("*") != 2 or re.findall(r"\[(\d+)\*\]", partner) != ["2"]
            or product.count("*") != 3 or any(product.count(f"[{site}*]") != 1 for site in (1, 2, 3))
            or len(_ACYL_THIRD.findall(product)) != 1):
        return None
    first = {row["reactants"][0] for row in table["rows"]}
    second = {row["reactants"][1] for row in table["rows"]}
    if first & second or {row["product"] for row in table["rows"]} & (first | second):
        return None
    # The substrate explicitly attaches R3 to the carbonyl carbon. Keep the same
    # attachment in the product, including both ester and ketone substitutions.
    return {"scaffold": _ACYL_THIRD.sub("C(=O)[3*]", product),
            "required": {**{label: ["R3"] for label in sorted(first)},
                         **{label: ["R1", "R2"] for label in sorted(second)}}}


def expand_legend_products(table, contract, entries):
    """Expand only complete, uniquely identified legend assignments."""
    definitions = {}
    for item in entries:
        if not isinstance(item, dict):
            return []
        label = str(item.get("label") or "").strip().casefold()
        if label in definitions or label not in contract["required"]:
            return []
        axes = contract["required"][label]
        if any(item.get(axis) for axis in {"R1", "R2", "R3"} - set(axes)):
            return []
        fragments = {axis: legend_fragment(item.get(axis)) for axis in axes}
        if any(fragment is None for fragment in fragments.values()):
            return []
        definitions[label] = fragments
    if definitions.keys() != contract["required"].keys():
        return []
    settings = Chem.MolzipParams()
    settings.label = Chem.MolzipLabel.Isotope
    products = []
    with rdBase.BlockLogs():
        for row in table["rows"]:
            substrate, partner = row["reactants"]
            fragments = {**definitions[substrate], **definitions[partner]}
            joined = ".".join([contract["scaffold"], *(f"[{axis[1:]}*]{fragment}" for axis, fragment in fragments.items())])
            if (molecule := Chem.MolFromSmiles(joined)) is None:
                return []
            try:
                molecule = Chem.molzip(molecule, settings)
                Chem.SanitizeMol(molecule)
            except (RuntimeError, ValueError):
                return []
            if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()) or len(Chem.GetMolFrags(molecule)) != 1:
                return []
            products.append({**row, "smiles": Chem.MolToSmiles(molecule)})
    return products


def _scope_bindings(reactions, products):
    by_label = {product["product"]: product for product in products}
    if len(reactions) != len(by_label):
        return None
    matches = []
    for row in reactions:
        if len(row["products"]) != 1:
            return None
        [molecule] = row["products"]
        label = str(molecule.get("label") or "").strip().casefold()
        product = by_label.pop(label, None)
        if not product:
            return None
        reactants = {str(item.get("label") or "").strip().casefold() for item in row["reactants"]}
        yields = [str(item.get("text") or "").replace(" ", "") for item in row["additional_info"] + row["conditions"]
                  if item.get("role") == "yield"]
        if reactants != set(product["reactants"]) or yields != [product["yield"]]:
            return None
        matches.append((molecule, product))
    return matches


def _assigned_stereo_sites(molecule):
    sites = set()
    for info in Chem.FindPotentialStereo(molecule):
        if info.specified != Chem.StereoSpecified.Specified:
            continue
        if info.type == Chem.StereoType.Atom_Tetrahedral:
            sites.add((info.centeredOn,))
        elif info.type == Chem.StereoType.Bond_Double:
            bond = molecule.GetBondWithIdx(info.centeredOn)
            sites.add(tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))))
        else:
            return None
    return sites


def _agrees_beyond_stereochemistry(previous, drawn):
    """Allow stereo corrections only when the drawing covers the prior assigned sites."""
    prior_sites, drawn_sites = _assigned_stereo_sites(previous), _assigned_stereo_sites(drawn)
    if prior_sites is None or drawn_sites is None or previous.GetStereoGroups() or drawn.GetStereoGroups():
        return False
    Chem.RemoveStereochemistry(previous)
    Chem.RemoveStereochemistry(drawn)
    if Chem.MolToSmiles(previous) != Chem.MolToSmiles(drawn):
        return False
    return any(all(tuple(sorted(mapping[index] for index in site)) in drawn_sites for site in prior_sites)
               for mapping in drawn.GetSubstructMatches(previous, uniquify=False))


def _merge_scope_products(primary, products, model, crop_hash):
    updated = deepcopy(primary)
    matches = _scope_bindings(updated["output"]["reactions"], products)
    if not matches:
        return None
    added = corrected = confirmed = 0
    for molecule, product in matches:
        if existing := molecule.get("smiles"):
            with rdBase.BlockLogs():
                previous = Chem.MolFromSmiles(existing)
                drawn = Chem.MolFromSmiles(product["smiles"])
            if previous is None or drawn is None:
                return None
            changed = Chem.MolToSmiles(previous) != Chem.MolToSmiles(drawn)
            if changed:
                if not _agrees_beyond_stereochemistry(previous, drawn):
                    return None
                molecule["scaffold_legend_prior_smiles"] = existing
                corrected += 1
            else:
                confirmed += 1
        else:
            added += 1
        molecule.update(smiles=product["smiles"], smiles_source="native_rxnim_legend",
                        scaffold_legend_source={"model": model, "diagram_sha256": crop_hash,
                                               "table_quote": product["quote"], "bbox": product["bbox"]})
    updated["scaffold_legend_review"] = {"model": model, "products_added": added, "products_corrected": corrected,
                                         "products_confirmed": confirmed, "diagram_sha256": crop_hash}
    return updated


def _render_diagram(source, page, bbox):
    dpi = 750
    left, top, right, bottom = (round(point * dpi / 72) for point in bbox)
    return subprocess.check_output(
        ["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi), "-png", "-singlefile",
         "-x", str(left), "-y", str(top), "-W", str(right - left), "-H", str(bottom - top), str(source)],
        stderr=subprocess.PIPE,
    )


def _read_legend(model, client, legend, required, cache_dir):
    import llm_client as llm
    from pdf_targeted import _cached_response, _response_cache_key

    instructions = (
        "Read only the printed R-group legend below the reaction diagram. "
        "Transcribe each compound identifier and its formula assignments, including "
        "each printed aromatic locant and subscript. Do not interpret the reaction or draw structures. "
        "Return JSON with one entries list. Each entry contains label and its requested R slots as keys. "
        "If a formula cannot be read, use null. The identifiers and slots to return are "
        + json.dumps(required, separators=(",", ":"))
    )
    message = [{"role": "user", "content": [
        {"type": "text", "text": instructions},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(legend).decode("ascii")}},
    ]}]
    options = llm.model_kwargs(model, max_tokens=4000)

    def parse(raw):
        decoded = llm.loads_lenient(raw)
        if not isinstance(decoded, dict) or not isinstance(decoded.get("entries"), list):
            raise ValueError("Incomplete legend transcription")
        return decoded

    def request():
        answer, _ = llm.final_json_call(client, model, message, options, stream=True, max_rounds=1)
        if len(answer.choices) != 1 or answer.choices[0].finish_reason != "stop":
            raise ValueError("Legend transcription did not finish")
        raw = answer.choices[0].message.content
        return parse(raw), raw

    if cache_dir is None:
        return request()[0]["entries"]
    cache_dir = Path(cache_dir)
    key = _response_cache_key(client, model, options, message)
    return _cached_response(cache_dir / f"{key}.json", key, parse, request)["entries"]


def review_scaffold_scope(figure, primary, source, predict_native, client, model, cache_dir, *, native_result=None):
    """Try a measured scope with a supported original RxnIM scaffold before a full reread."""
    import pdfplumber
    from performance_profile import pdf_stage

    if primary.get("targeted_role") != "substrate_scope":
        return None
    try:
        with pdf_stage("prepare_scaffold_legend"):
            with pdfplumber.open(source) as pdf:
                page = pdf.pages[figure["page"] - 1]
                table = read_scope_legend_table(page.crop(figure["bbox"]))
            if not table or not _scope_bindings(primary["output"]["reactions"], table["rows"]):
                return None
            templates = native_result["native_templates"] if native_result is not None else predict_native(figure["image"])
            contract = native_legend_contract(table, templates)
            if not contract:
                return None
            legend = _render_diagram(source, figure["page"], table["diagram_bbox"])
        with pdf_stage("read_scaffold_legend"):
            entries = _read_legend(model, client, legend, contract["required"], cache_dir)
    except (APIError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
        return None
    products = expand_legend_products(table, contract, entries)
    if not products:
        return None
    amended = _merge_scope_products(primary, products, model, sha256(legend).hexdigest())
    if amended and native_result is not None:
        amended["scaffold_legend_review"]["native_producer"] = native_result["native_producer"]
    return amended
