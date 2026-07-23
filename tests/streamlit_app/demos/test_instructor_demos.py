"""Tests for Instructor demo functions."""

from streamlit_app.demos.instructor_demos import (
    format_extraction_prompt,
    manual_classify_ticket,
    manual_invoice_extraction,
    manual_nested_extraction,
    validate_invoice_math,
)


class TestFormatExtractionPrompt:
    def test_includes_input_text(self):
        text = "Invoice #123 for Acme Corp. Total: $100.00"
        prompt = format_extraction_prompt(text)

        assert text in prompt
        assert "invoice" in prompt.lower()


class TestManualInvoiceExtraction:
    def test_extracts_total_and_status(self):
        text = "Invoice #2024001 for Jane Smith. Total: $2275.77. Status: paid."
        result = manual_invoice_extraction(text)

        assert result["total_amount"] == "$2275.77"
        assert result["payment_status"] == "paid"

    def test_returns_none_for_missing_total(self):
        text = "Invoice for Jane Smith. Status: pending."
        result = manual_invoice_extraction(text)

        assert result["total_amount"] is None
        assert result["payment_status"] == "pending"

    def test_customer_name_is_not_extracted(self):
        text = "Invoice for Jane Smith. Total: $100.00."
        result = manual_invoice_extraction(text)

        assert result["customer_name"] is None


class TestManualClassifyTicket:
    def test_detects_billing_and_urgency(self):
        result = manual_classify_ticket("URGENT: I was charged twice, please refund.")
        assert result["category"] == "billing"
        assert result["priority"] == "high"

    def test_defaults_to_other_and_low(self):
        result = manual_classify_ticket("Just saying hi.")
        assert result["category"] == "other"
        assert result["priority"] == "low"


class TestManualNestedExtraction:
    def test_extracts_customer_and_items(self):
        text = "Order for Jane Smith, ship to 12 Baker Street, London. Items: 2 x Wireless Mouse."
        result = manual_nested_extraction(text)
        assert result["customer_name"] == "Jane Smith"
        assert result["items"] == [{"quantity": 2, "description": "Wireless Mouse"}]

    def test_missing_items_returns_empty_list(self):
        result = manual_nested_extraction("Order for Jane Smith.")
        assert result["items"] == []


class TestValidateInvoiceMath:
    def test_valid_invoice_passes(self):
        items = [
            {"quantity": 2, "unit_price": 50.0},
            {"quantity": 1, "unit_price": 25.0},
        ]
        assert validate_invoice_math(items, subtotal=125.0, tax_rate=0.1, total=137.5) is True

    def test_invalid_subtotal_fails(self):
        items = [{"quantity": 1, "unit_price": 100.0}]
        assert validate_invoice_math(items, subtotal=50.0, tax_rate=0.1, total=110.0) is False

    def test_invalid_total_fails(self):
        items = [{"quantity": 1, "unit_price": 100.0}]
        assert validate_invoice_math(items, subtotal=100.0, tax_rate=0.1, total=100.0) is False

    def test_empty_items_pass_when_zero(self):
        assert validate_invoice_math([], subtotal=0.0, tax_rate=0.0, total=0.0) is True
