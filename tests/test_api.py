def test_health_endpoint(api_client):
    r = api_client.get("/api/health")
    assert r.status_code in (200, 503)
    assert "status" in r.json()


def test_analytics_endpoint_no_filters(api_client):
    r = api_client.get("/api/analytics")
    assert r.status_code == 200
    data = r.json()
    assert data["revenue"]["completed_only"]["net_pkr"] == 96508360.0


def test_analytics_endpoint_city_filter(api_client):
    r = api_client.get("/api/analytics", params={"city": "Lahore"})
    assert r.status_code == 200
    assert r.json()["summary"]["order_count"] == 902


def test_analytics_endpoint_invalid_city_returns_400(api_client):
    r = api_client.get("/api/analytics", params={"city": "Nairobi"})
    assert r.status_code == 400


def test_analytics_endpoint_invalid_status_returns_400(api_client):
    r = api_client.get("/api/analytics", params={"status": "Shipped"})
    assert r.status_code == 400


def test_complaints_endpoint(api_client):
    r = api_client.get("/api/complaints")
    assert r.status_code == 200
    data = r.json()
    assert data["category_counts"]["Positive Feedback"] == 639


def test_classify_endpoint(api_client):
    r = api_client.post(
        "/api/classify", json={"text": "The product stopped working after two days."}
    )
    assert r.status_code == 200
    assert r.json()["category"] == "Product Defect"


def test_classify_endpoint_rejects_empty_text(api_client):
    r = api_client.post("/api/classify", json={"text": ""})
    assert r.status_code == 422


def test_classify_endpoint_rejects_oversized_text(api_client):
    r = api_client.post("/api/classify", json={"text": "x" * 5000})
    assert r.status_code == 422


def test_rag_endpoint_sufficient(api_client):
    r = api_client.post(
        "/api/rag", json={"query": "What is the company's refund policy?"}
    )
    assert r.status_code == 200
    data = r.json()
    assert data["sufficient"] is True
    assert len(data["citations"]) > 0


def test_rag_endpoint_insufficient(api_client):
    r = api_client.post("/api/rag", json={"query": "What is the weather like today?"})
    assert r.status_code == 200
    assert r.json()["sufficient"] is False


def test_rag_endpoint_bounds_top_k(api_client):
    r = api_client.post("/api/rag", json={"query": "refund policy", "top_k": 999})
    assert r.status_code == 422  # exceeds RAG_TOP_K_MAX


def test_rag_endpoint_rejects_empty_query(api_client):
    r = api_client.post("/api/rag", json={"query": ""})
    assert r.status_code == 422


def test_ask_endpoint_official_query(api_client):
    r = api_client.post(
        "/api/ask", json={"query": "Which product generated the highest revenue?"}
    )
    assert r.status_code == 200
    data = r.json()
    assert "Data Analyst Agent" in data["routed_to"]
    assert "Cooler" in data["answer"]


def test_ask_endpoint_unknown_intent(api_client):
    r = api_client.post("/api/ask", json={"query": "What is the capital of France?"})
    assert r.status_code == 200
    assert "unknown_intent" in r.json()["warnings"]


def test_ask_endpoint_rejects_missing_query(api_client):
    r = api_client.post("/api/ask", json={})
    assert r.status_code == 422


def test_no_raw_traceback_leaks_on_malformed_json(api_client):
    r = api_client.post(
        "/api/classify", data="not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code in (400, 422)
    assert "Traceback" not in r.text
