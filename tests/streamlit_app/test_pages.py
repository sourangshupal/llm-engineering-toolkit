"""Integration tests for Streamlit pages using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).parent.parent.parent / "streamlit_app"


class TestHomePage:
    def test_home_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "Home.py")).run(timeout=10)
        assert not at.exception
        assert "LLM Libraries" in at.title[0].value

    def test_global_settings_visible(self):
        at = AppTest.from_file(str(APP_DIR / "Home.py")).run(timeout=10)
        assert len(at.toggle) >= 2
        assert len(at.text_input) >= 3


class TestInstructorPage:
    def test_instructor_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "01_Instructor.py")).run()
        assert not at.exception
        assert "Instructor" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "01_Instructor.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "Overview" in tabs
        assert "Core Extraction" in tabs
        assert "Validators" in tabs
        assert "Streaming" in tabs


class TestOutlinesPage:
    def test_outlines_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "02_Outlines.py")).run()
        assert not at.exception
        assert "Outlines" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "02_Outlines.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "JSON from Pydantic" in tabs
        assert "Regex-Guided" in tabs
        assert "CFG SQL" in tabs


class TestGuidancePage:
    def test_guidance_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "03_Guidance.py")).run()
        assert not at.exception
        assert "Guidance" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "03_Guidance.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "select() Classification" in tabs
        assert "JSON Schema" in tabs
        assert "CFG SQL" in tabs


class TestPromptfooPage:
    def test_promptfoo_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "04_Promptfoo.py")).run()
        assert not at.exception
        assert "Promptfoo" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "04_Promptfoo.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "Eval Suite" in tabs
        assert "RAG Testing" in tabs
        assert "Red Team" in tabs


class TestBraintrustPage:
    def test_braintrust_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "05_Braintrust.py")).run()
        assert not at.exception
        assert "Braintrust" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "05_Braintrust.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "Experiments" in tabs
        assert "A/B Testing" in tabs
        assert "Agent Tracing" in tabs


class TestDSPyPage:
    def test_dspy_page_renders(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "06_DSPy.py")).run()
        assert not at.exception
        assert "DSPy" in at.title[0].value

    def test_tabs_present(self):
        at = AppTest.from_file(str(APP_DIR / "pages" / "06_DSPy.py")).run()
        tabs = [t.label for t in at.tabs]
        assert "Signatures" in tabs
        assert "Optimizers" in tabs
        assert "RAG with Assertions" in tabs
        assert "ReAct Agent" in tabs
