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


class TestDirectedNodeLinks:
    """Test that node_links are stored directed and reverse links are preserved."""

    def test_directed_storage(self):
        """insert_node_link stores directed (source=referencing, target=referenced)."""
        import sqlite3
        from src.melode_kg.db import Database
        db = Database(":memory:")
        db.connect()
        # Create minimal document and nodes for FK constraints
        db.upsert_document("d1", "a.md", 0.0)
        db.upsert_document("d2", "b.md", 0.0)
        db.insert_node("n1", "d1", "content", 5, True, True)
        db.insert_node("n2", "d2", "content", 5, True, True)
        db.commit()

        # n1 references n2 — stored as (n1, n2), NOT canonical (min, max)
        db.insert_node_link("n1", "n2")
        db.commit()

        links = db.get_all_node_links()
        assert len(links) == 1
        assert links[0]["source_id"] == "n1"
        assert links[0]["target_id"] == "n2"

    def test_outgoing_delete_preserves_reverse(self):
        """delete_outgoing_node_links only removes links where node is source."""
        from src.melode_kg.db import Database
        db = Database(":memory:")
        db.connect()
        db.upsert_document("d1", "a.md", 0.0)
        db.upsert_document("d2", "b.md", 0.0)
        db.insert_node("n1", "d1", "content", 5, True, True)
        db.insert_node("n2", "d2", "content", 5, True, True)
        db.commit()

        # n1 → n2 (A references B)
        db.insert_node_link("n1", "n2")
        # n2 → n1 (B also references A)
        db.insert_node_link("n2", "n1")
        db.commit()

        # Re-resolve doc B (n2) — only delete n2's outgoing links
        db.delete_outgoing_node_links(["n2"])
        db.commit()

        # n1 → n2 should still exist (A's link to B preserved)
        links = db.get_all_node_links()
        assert len(links) == 1
        assert links[0]["source_id"] == "n1"
        assert links[0]["target_id"] == "n2"

    def test_get_node_links_for_node_both_directions(self):
        """get_node_links_for_node returns neighbors from both directions."""
        from src.melode_kg.db import Database
        db = Database(":memory:")
        db.connect()
        db.upsert_document("d1", "a.md", 0.0)
        db.upsert_document("d2", "b.md", 0.0)
        db.insert_node("n1", "d1", "content", 5, True, True)
        db.insert_node("n2", "d2", "content", 5, True, True)
        db.commit()

        # Only n1 → n2 (unidirectional reference)
        db.insert_node_link("n1", "n2")
        db.commit()

        # Both nodes should see each other as linked
        assert "n2" in db.get_node_links_for_node("n1")
        assert "n1" in db.get_node_links_for_node("n2")


class TestResolveIncomingReferences:
    """Test that re-ingesting a target doc repairs links from other docs."""

    def test_incoming_links_repaired(self):
        """After B is re-ingested with new node IDs, A's link to B is repaired."""
        from src.melode_kg.db import Database
        db = Database(":memory:")
        db.connect()

        # Set up: doc A references doc B
        db.upsert_document("dA", "/vault/topic_A.md", 0.0)
        db.upsert_document("dB", "/vault/topic_B.md", 0.0)
        db.insert_node("nA1", "dA", "See [[topic_B]]", 5, True, True)
        db.insert_node("nB_old", "dB", "B content", 5, True, True)
        db.commit()

        # A has a raw_reference to B and a node_link to old B root
        db.insert_raw_reference("nA1", "topic_B", "")
        db.insert_node_link("nA1", "nB_old")
        db.commit()

        # Verify link exists
        assert "nB_old" in db.get_node_links_for_node("nA1")

        # Simulate B being re-ingested: old node deleted, new node created
        db.conn.execute("DELETE FROM nodes WHERE node_id = 'nB_old'")
        db.insert_node("nB_new", "dB", "B new content", 5, True, True)
        db.commit()

        # CASCADE should have deleted the old link
        assert db.get_node_links_for_node("nA1") == []

        # Now simulate resolve_incoming_references for B
        # Find raw_references pointing to "topic_B"
        incoming = db.get_raw_references_by_target("topic_B")
        assert len(incoming) == 1
        assert incoming[0]["node_id"] == "nA1"

        # Resolve: look up topic_B.md → dB → root node nB_new
        target_doc = db.find_doc_by_filename("topic_B.md")
        assert target_doc is not None
        root = db.get_root_node_for_doc(target_doc["doc_id"])
        assert root is not None
        assert root["node_id"] == "nB_new"

        # Create the repaired link
        db.insert_node_link("nA1", "nB_new")
        db.commit()

        # Verify the repaired link
        assert "nB_new" in db.get_node_links_for_node("nA1")
        assert "nA1" in db.get_node_links_for_node("nB_new")
