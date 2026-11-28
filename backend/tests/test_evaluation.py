
from app.services.evaluation_service import EvaluationService


evaluator = EvaluationService()


def test_good_response():

    prompt = "Explain machine learning"

    response = """
    Machine learning is a branch of artificial intelligence
    that enables computers to learn patterns from data.
    It uses algorithms to identify relationships and make
    predictions without explicitly programming every rule.
    Common applications include recommendation systems,
    fraud detection, image recognition and forecasting.
    """

    result = evaluator.evaluate(prompt, response)

    assert result["quality_score"] >= 70
    assert result["status"] == "PASS"


def test_empty_response():

    result = evaluator.evaluate(
        prompt="Explain AI",
        response=""
    )

    assert result["status"] == "FAIL"
    assert "EMPTY_RESPONSE" in result["flags"]


def test_short_response():

    result = evaluator.evaluate(
        prompt="Explain artificial intelligence",
        response="AI is technology."
    )

    assert "SHORT_RESPONSE" in result["flags"]


def test_repetitive_response():

    response = "AI AI AI AI AI AI AI AI AI AI AI AI"

    result = evaluator.evaluate(
        prompt="Explain machine learning",
        response=response
    )

    assert "HIGH_REPETITION" in result["flags"]


def test_evaluation_score_range():

    result = evaluator.evaluate(
        prompt="Explain Python programming",
        response=(
            "Python is a programming language used "
            "for software development, automation, "
            "data analysis and machine learning."
        )
    )

    assert 0 <= result["quality_score"] <= 100


def test_report_structure():

    result = evaluator.evaluate(
        prompt="What is AI?",
        response="Artificial intelligence enables machines to perform tasks."
    )

    assert "quality_score" in result
    assert "status" in result
    assert "checks" in result
    assert "flags" in result
    assert "explanation" in result
    assert "evaluated_at" in result
