"""Tests for Obsidian [[reference]] parsing and resolution."""
import re
import pytest


# Re-define the regex here to avoid importing the full ingest module
# (which has heavy transitive deps like pymilvus, httpx)
_OBSIDIAN_REF_RE = re.compile(r"\[\[([^\]|#]+?)(?:#([^\]|]+?))?(?:\|([^\]]+?))?\]\]")


def _parse_references(text: str) -> list[tuple[str, str]]:
    """Extract (ref_name, ref_heading) pairs from text."""
    refs: list[tuple[str, str]] = []
    for m in _OBSIDIAN_REF_RE.finditer(text):
        ref_name = m.group(1).strip()
        ref_heading = (m.group(2) or "").strip()
        refs.append((ref_name, ref_heading))
    return refs


class TestReferenceRegex:
    def test_simple_ref(self):
        text = "See [[topic_B]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 1
        assert matches[0].group(1) == "topic_B"
        assert matches[0].group(2) is None
        assert matches[0].group(3) is None

    def test_ref_with_alias(self):
        text = "See [[topic_B|displayed text]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 1
        assert matches[0].group(1) == "topic_B"
        assert matches[0].group(2) is None
        assert matches[0].group(3) == "displayed text"

    def test_ref_with_heading(self):
        text = "See [[topic_B#introduction]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 1
        assert matches[0].group(1) == "topic_B"
        assert matches[0].group(2) == "introduction"
        assert matches[0].group(3) is None

    def test_ref_with_heading_and_alias(self):
        text = "See [[topic_B#intro|the intro]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 1
        assert matches[0].group(1) == "topic_B"
        assert matches[0].group(2) == "intro"
        assert matches[0].group(3) == "the intro"

    def test_multiple_refs(self):
        text = "See [[topic_A]] and [[topic_B#section|alias]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 2
        assert matches[0].group(1) == "topic_A"
        assert matches[1].group(1) == "topic_B"

    def test_ref_with_spaces(self):
        text = "See [[My Topic]] for details."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 1
        assert matches[0].group(1) == "My Topic"

    def test_no_refs(self):
        text = "No references here."
        matches = list(_OBSIDIAN_REF_RE.finditer(text))
        assert len(matches) == 0


class TestParseReferences:
    def test_parse_simple(self):
        refs = _parse_references("See [[topic_B]] here")
        assert refs == [("topic_B", "")]

    def test_parse_with_heading(self):
        refs = _parse_references("See [[topic_B#section]] here")
        assert refs == [("topic_B", "section")]

    def test_parse_multiple(self):
        refs = _parse_references("See [[A]] and [[B#h|alias]]")
        assert len(refs) == 2
        assert ("A", "") in refs
        assert ("B", "h") in refs


class TestDisplayContentUpdate:
    """Test the display_content replacement logic."""

    def _update_display(self, text, resolved):
        """Simulate display_content update logic from ingest.py."""
        new_display = text
        for m in _OBSIDIAN_REF_RE.finditer(text):
            ref_name = m.group(1).strip()
            ref_heading = (m.group(2) or "").strip()
            key = (ref_name, ref_heading)
            if key in resolved:
                target_nid, _ = resolved[key]
                short_id = target_nid[:8]
                original = m.group(0)
                if ref_heading and m.group(3):
                    replacement = f"[[{ref_name}#{ref_heading} ({short_id})|{m.group(3)}]]"
                elif ref_heading:
                    replacement = f"[[{ref_name}#{ref_heading} ({short_id})]]"
                elif m.group(3):
                    replacement = f"[[{ref_name} ({short_id})|{m.group(3)}]]"
                else:
                    replacement = f"[[{ref_name} ({short_id})]]"
                new_display = new_display.replace(original, replacement, 1)
        return new_display

    def test_simple_ref_update(self):
        text = "See [[topic_B]] for details."
        resolved = {("topic_B", ""): ("a1b2c3d4-full-uuid", "topic_B")}
        result = self._update_display(text, resolved)
        assert result == "See [[topic_B (a1b2c3d4)]] for details."

    def test_heading_ref_update(self):
        text = "See [[topic_B#intro]] for details."
        resolved = {("topic_B", "intro"): ("deadbeef-full-uuid", "topic_B")}
        result = self._update_display(text, resolved)
        assert result == "See [[topic_B#intro (deadbeef)]] for details."

    def test_alias_ref_update(self):
        text = "See [[topic_B|the topic]] for details."
        resolved = {("topic_B", ""): ("a1b2c3d4-full-uuid", "topic_B")}
        result = self._update_display(text, resolved)
        assert result == "See [[topic_B (a1b2c3d4)|the topic]] for details."

    def test_heading_alias_ref_update(self):
        text = "See [[topic_B#intro|read this]] for details."
        resolved = {("topic_B", "intro"): ("cafebabe-full-uuid", "topic_B")}
        result = self._update_display(text, resolved)
        assert result == "See [[topic_B#intro (cafebabe)|read this]] for details."

    def test_unresolved_ref_unchanged(self):
        text = "See [[unknown_topic]] for details."
        resolved = {}
        result = self._update_display(text, resolved)
        assert result == text

    def test_multiple_refs_mixed(self):
        text = "See [[A]] and [[B]] here."
        resolved = {("A", ""): ("11111111-uuid", "A")}
        result = self._update_display(text, resolved)
        assert "[[A (11111111)]]" in result
        assert "[[B]]" in result  # B unresolved, unchanged
