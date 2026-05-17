import os, sys
os.environ['ANTHROPIC_API_KEY'] = 'test'

# patch anthropic before import
import anthropic
anthropic.Anthropic.__init__ = lambda self, **kw: None

from vector_store import CatalogVectorStore
vs = CatalogVectorStore('catalog.json')
vs.build()

import main
main.store = vs

from main import _detect_intent, _extract_json, _validate_recs, Message

# ── JSON extraction ─────────────────────────────────────────────────────────────
import json

# Bare JSON
bare = '{"reply": "Hello", "recommendations": [], "end_of_conversation": false}'
r = _extract_json(bare)
assert r and r["reply"] == "Hello", f"Failed bare: {r}"
print("✓ JSON extraction: bare")

# Markdown fence
fence = '```json\n{"reply": "Hi", "recommendations": [], "end_of_conversation": false}\n```'
r2 = _extract_json(fence)
assert r2 and r2["reply"] == "Hi", f"Failed fence: {r2}"
print("✓ JSON extraction: markdown fence")

# ── Validation ──────────────────────────────────────────────────────────────────
valid = _validate_recs([
    {"name": "Java 8 (New)", "url": "https://www.shl.com/solutions/products/product-catalog/view/java-8-new/", "test_type": "K"},
    {"name": "FAKE", "url": "https://www.shl.com/fake/", "test_type": "K"},
])
assert len(valid) == 1, f"Expected 1 got {len(valid)}: {valid}"
assert valid[0].name == "Java 8 (New)"
print("✓ Validation: hallucination stripped")

# name fallback
valid2 = _validate_recs([
    {"name": "OPQ32r", "url": "https://bad-url.com/", "test_type": "P"},
])
assert len(valid2) == 1, f"Expected 1 got {len(valid2)}"
assert "OPQ" in valid2[0].name
print("✓ Validation: name fallback recovery")

# ── Retrieval ───────────────────────────────────────────────────────────────────
java_r = vs.search("Java developer stakeholder communication mid-level", top_k=5)
names = [a["name"] for a in java_r]
assert any("Java" in n for n in names), f"No Java in {names}"
print("✓ Retrieval: Java query")

pers_r = vs.search("personality sales manager", top_k=5)
types = set(t for a in pers_r for t in a["test_types"])
assert "P" in types, f"No P in {types}"
print("✓ Retrieval: personality query")

cc_r = vs.search("call center agent", top_k=3)
names2 = [a["name"] for a in cc_r]
assert any("Center" in n or "center" in n.lower() for n in names2), names2
print("✓ Retrieval: call center query")

print()
print("=" * 45)
print("ALL TESTS PASSED ✓")
print("=" * 45)
