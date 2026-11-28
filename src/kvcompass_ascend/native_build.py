"""Apply audited portability repairs to a build copy of the immutable upstream source."""

import hashlib
import json
from pathlib import Path

PORTABILITY_REVISION = 1
LUDO_HEADER = "realmachine/deps/smash/Ludo/ludo_cp_dp.h"
OTHELLO_HEADER = "realmachine/deps/smash/Othello/othello_cp_dp.h"
BINDING = "realmachine/src/ludo/ludo_binding.cpp"

# Use explicit signed arithmetic, including locator bit packing and negative status codes.
# The count is checked against the pinned source; an upstream change requires a new audit.
REPAIRS = {
    LUDO_HEADER: (
        ("#pragma once", "#pragma once\n\n#include <stdexcept>", 1),
        ("char target_slot = -1;", "int target_slot = -1;", 1),
        ("inline char FindFreeSlot(", "inline int FindFreeSlot(", 2),
        ("char free_slot = FindFreeSlot(entry.bucket);", "int free_slot = FindFreeSlot(entry.bucket);", 1),
        ("char slotWithNewKey = -1", "int slotWithNewKey = -1", 1),
        ("char firstUnusedNewSlot = -1;", "int firstUnusedNewSlot = -1;", 1),
        (
            "    OthelloUpdateResult result = registerKey(k, 1 - toFirstBucket, !!path);",
            "    if (b >= buckets_.size() || slot >= kSlotsPerBucket) {\n"
            '      throw std::out_of_range("Ludo putItem bucket/slot outside table");\n'
            "    }\n"
            "    OthelloUpdateResult result = registerKey(k, 1 - toFirstBucket, !!path);",
            1,
        ),
    ),
    OTHELLO_HEADER: (
        ("char status = 0;", "signed char status = 0;", 1),
        ("char left = char(offset + VDL - 64);", "int left = int(offset) + int(VDL) - 64;", 2),
        ("char left = char(offset + L - 64);", "int left = int(offset) + int(L) - 64;", 2),
        ("left = char(left < 0 ? 0 : left);", "left = left < 0 ? 0 : left;", 2),
    ),
    BINDING: (
        ("#include <cstring>", "#include <cstring>\n#include <limits>\n#include <utility>", 1),
        (
            "using SmashDP    = DataPlaneLudo<K, V, VL>;",
            "using SmashDP    = DataPlaneLudo<K, V, VL>;\n"
            "using SlotIndex = decltype(std::declval<const SmashCP&>().FindFreeSlot(uint32_t{}));\n"
            'static_assert(std::numeric_limits<SlotIndex>::is_signed, "slot sentinel must be signed");\n'
            "static_assert(std::numeric_limits<decltype(OthelloUpdateResult{}.status)>::is_signed,\n"
            '              "Othello negative status must be signed");',
            1,
        ),
        (
            "    m.doc() = LUDO_MODULE_DOC;",
            "    m.doc() = LUDO_MODULE_DOC;\n"
            '    m.def("portability_info", []() {\n'
            "        py::dict info;\n"
            '        info["revision"] = 1;\n'
            '        info["plain_char_signed"] = std::numeric_limits<char>::is_signed;\n'
            '        info["slot_index_signed"] = std::numeric_limits<SlotIndex>::is_signed;\n'
            '        info["othello_status_signed"] =\n'
            "            std::numeric_limits<decltype(OthelloUpdateResult{}.status)>::is_signed;\n"
            "        return info;\n"
            "    });",
            1,
        ),
    ),
}


def bundled_root():
    installed = Path(__file__).resolve().parent / "_vendor/kvcompass"
    if (installed / "source_manifest.json").is_file():
        return installed
    return Path(__file__).resolve().parents[2] / "third_party/kvcompass"


def repair_text(relative, text):
    for old, new, count in REPAIRS.get(relative, ()):
        if text.count(old) != count:
            raise ValueError(f"Native repair context changed: {relative}: {old!r}")
        text = text.replace(old, new)
    return text


def prepare_sources(original, destination):
    """Copy only the locked build closure; never rewrite original or bundled files."""
    original, destination = Path(original).resolve(), Path(destination).resolve()
    if original == destination:
        raise ValueError("prepared source must be distinct from original source")
    manifest = json.loads((bundled_root() / "source_manifest.json").read_text(encoding="utf-8"))
    records = {}
    for relative in manifest["files"]:
        source, target = original / relative, destination / relative
        data = source.read_bytes()
        before = hashlib.sha256(data).hexdigest()
        if relative in REPAIRS:
            data = repair_text(relative, data.decode("utf-8").replace("\r\n", "\n")).encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records[relative] = {
            "input_sha256": before,
            "prepared_sha256": hashlib.sha256(data).hexdigest(),
            "modified": relative in REPAIRS,
        }
    report = {
        "portability_revision": PORTABILITY_REVISION,
        "original_root": str(original),
        "prepared_root": str(destination),
        "files": records,
    }
    (destination / "repairs.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def binding_portability(binding):
    check = getattr(binding, "portability_info", None)
    if not callable(check):
        raise RuntimeError("old native binding: rebuild with scripts/build_ludo.py (portability revision 1)")
    info = check()
    if (
        not isinstance(info, dict)
        or info.get("revision") != PORTABILITY_REVISION
        or info.get("slot_index_signed") is not True
        or info.get("othello_status_signed") is not True
    ):
        raise RuntimeError("native portability contract mismatch; rebuild the binding")
    return info


def save_progress(path, result):
    """Publish the last completed Python checkpoint before a possible native signal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".progress.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
