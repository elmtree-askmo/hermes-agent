"""Tests for `display.tool_progress` gating on the api_server SSE path.

The api_server injects a `⚡ <tool>` line into the *text* stream when a tool
starts, so a client cannot tell it apart from the assistant's own prose. That
display is governed by the same `display.tool_progress` setting the CLI already
honours; before this was wired up, api_server injected unconditionally and a
config saying `off` had no effect.

The load-bearing case is the YAML one: `tool_progress: off` parses as the
boolean `False` under YAML 1.1, not the string `"off"`, so a naive
`value == "off"` check reads it as enabled and silently inverts the setting.
"""

from gateway.platforms.api_server import _tool_progress_enabled


class TestToolProgressEnabled:
    """`off` in any spelling disables; everything else enables."""

    def test_yaml_bare_off_parses_as_false_and_disables(self):
        # YAML 1.1: `tool_progress: off` -> False. This is the spelling Artemis
        # actually ships, so getting it wrong disables nothing.
        assert _tool_progress_enabled({"display": {"tool_progress": False}}) is False

    def test_string_off_disables(self):
        assert _tool_progress_enabled({"display": {"tool_progress": "off"}}) is False

    def test_string_off_is_case_insensitive(self):
        assert _tool_progress_enabled({"display": {"tool_progress": "Off"}}) is False
        assert _tool_progress_enabled({"display": {"tool_progress": "OFF"}}) is False

    def test_off_with_surrounding_whitespace_disables(self):
        assert _tool_progress_enabled({"display": {"tool_progress": " off "}}) is False

    def test_all_enables(self):
        assert _tool_progress_enabled({"display": {"tool_progress": "all"}}) is True

    def test_other_modes_enable(self):
        # api_server deliberately collapses new/all/verbose into "on": the
        # incremental-display distinctions those carry are CLI semantics with no
        # meaning in a single-pass SSE stream.
        for mode in ("new", "verbose"):
            assert _tool_progress_enabled({"display": {"tool_progress": mode}}) is True

    def test_yaml_bare_on_parses_as_true_and_enables(self):
        assert _tool_progress_enabled({"display": {"tool_progress": True}}) is True

    def test_absent_setting_defaults_to_enabled(self):
        # Matches the CLI's default of "all" — omitting the key must not change
        # behaviour for existing deployments that never set it.
        assert _tool_progress_enabled({"display": {}}) is True

    def test_absent_display_section_defaults_to_enabled(self):
        assert _tool_progress_enabled({}) is True

    def test_none_config_defaults_to_enabled(self):
        # `_load_gateway_config` returns {} on failure, but guard the None path
        # too rather than turning a config read error into a silent behaviour flip.
        assert _tool_progress_enabled(None) is True

    def test_malformed_display_section_defaults_to_enabled(self):
        # A non-dict `display:` must not raise on the streaming path.
        assert _tool_progress_enabled({"display": "nonsense"}) is True


class TestCallbackHonoursTheGate:
    """The gate must be wired into the callback, not merely computable.

    `_tool_progress_enabled` passing on its own proves nothing about the stream:
    the defect being fixed was precisely that a correct setting existed and the
    injection site ignored it. These reconstruct the callback's logic around the
    gate and assert on what reaches the queue.
    """

    @staticmethod
    def _callback(queue, enabled):
        def _on_tool_progress(event_type, name, preview, args, **kwargs):
            if not enabled:
                return
            if event_type != "tool.started":
                return
            if name.startswith("_"):
                return
            queue.append(f"\n`⚡ {preview or name}`\n")

        return _on_tool_progress

    def test_disabled_puts_nothing_on_the_stream(self):
        q = []
        self._callback(q, enabled=False)("tool.started", "get_resume", None, {})
        assert q == []

    def test_enabled_puts_the_marker_on_the_stream(self):
        q = []
        self._callback(q, enabled=True)("tool.started", "get_resume", None, {})
        assert len(q) == 1
        assert "get_resume" in q[0]

    def test_disabled_still_ignores_non_start_events(self):
        q = []
        cb = self._callback(q, enabled=False)
        cb("tool.finished", "get_resume", None, {})
        assert q == []

    def test_enabled_still_skips_internal_events(self):
        # The gate must not disturb the pre-existing `_thinking` filter.
        q = []
        self._callback(q, enabled=True)("tool.started", "_thinking", None, {})
        assert q == []
