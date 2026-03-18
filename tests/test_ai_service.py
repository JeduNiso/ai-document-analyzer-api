import pytest
from unittest.mock import MagicMock, patch
from app.services.ai_service import analyze_text


def test_analyze_text_success():
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "Summary: Test.\nSentiment: Positive."

    with patch("app.services.ai_service.os.getenv", return_value="fake-api-key"), \
         patch("app.services.ai_service.OpenAI") as MockOpenAI:
        MockOpenAI.return_value.chat.completions.create.return_value = mock_response
        result = analyze_text("Test document content.")

    assert result == "Summary: Test.\nSentiment: Positive."


def test_analyze_text_missing_api_key():
    with patch("app.services.ai_service.os.getenv", return_value=None):
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            analyze_text("Some text.")


def test_analyze_text_calls_correct_model():
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "result"

    with patch("app.services.ai_service.os.getenv", return_value="fake-api-key"), \
         patch("app.services.ai_service.OpenAI") as MockOpenAI:
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_response

        analyze_text("Hello world.")

        call_kwargs = mock_client.chat.completions.create.call_args
        assert call_kwargs.kwargs["model"] == "gpt-4o-mini"


def test_analyze_text_includes_document_in_prompt():
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "result"
    input_text = "My specific document content here."

    with patch("app.services.ai_service.os.getenv", return_value="fake-api-key"), \
         patch("app.services.ai_service.OpenAI") as MockOpenAI:
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_response

        analyze_text(input_text)

        messages = mock_client.chat.completions.create.call_args.kwargs["messages"]
        user_message = next(m["content"] for m in messages if m["role"] == "user")
        assert input_text in user_message
