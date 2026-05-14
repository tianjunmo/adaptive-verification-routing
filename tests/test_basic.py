from src.baseline import threshold_router
from src.data_generator import generate_registration_data
from src.evaluation import evaluate_routes
from src.model import CostSensitiveRouter
from src.preprocessing import split_data


def test_data_generator_shape_and_columns():
    df = generate_registration_data(n_samples=200, seed=7)
    assert len(df) == 200
    assert "risk_score" in df.columns
    assert "abuse_label" in df.columns
    assert df["risk_score"].between(0, 1).all()


def test_baseline_outputs_valid_routes():
    df = generate_registration_data(n_samples=100, seed=8)
    X_train, X_test, y_train, y_test = split_data(df, seed=8)
    routes = threshold_router(X_test)
    assert len(routes) == len(X_test)
    assert set(routes).issubset({"silent", "sms", "document"})


def test_model_trains_and_evaluates():
    df = generate_registration_data(n_samples=500, seed=9)
    X_train, X_test, y_train, y_test = split_data(df, seed=9)
    model = CostSensitiveRouter(random_state=9)
    model.fit(X_train, y_train)
    routes = model.predict_routes(X_test)
    metrics = evaluate_routes(y_test, routes, "test_model")
    assert len(routes) == len(X_test)
    assert "expected_utility" in metrics
    assert 0 <= metrics["challenge_rate"] <= 1
