import uuid

INVOICE_ITEMS = [
    {
        "input": "Invoice INV-001 total 100.00 EUR",
        "expected_output": {"invoice_number": "INV-001", "total": 100.0},
        "metadata": {"difficulty": "easy"},
    },
    {
        "input": "Invoice INV-002 total 250.50 EUR",
        "expected_output": {"invoice_number": "INV-002", "total": 250.5},
    },
]


def config_payload(**overrides) -> dict:
    payload = {
        "name": "claude-baseline",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        "prompt_template": "Extract JSON from: {input}",
        "output_format": "json",
    }
    payload.update(overrides)
    return payload


async def create_dataset(client) -> str:
    response = await client.post(
        "/datasets", json={"name": "invoices", "version": "v1", "items": INVOICE_ITEMS}
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


class TestHealth:
    async def test_health_returns_ok(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestDatasets:
    async def test_create_and_fetch_roundtrip(self, client):
        dataset_id = await create_dataset(client)

        response = await client.get(f"/datasets/{dataset_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["name"] == "invoices"
        assert len(body["items"]) == 2
        assert body["items"][0]["expected_output"]["invoice_number"] == "INV-001"
        assert body["items"][0]["item_metadata"] == {"difficulty": "easy"}

    async def test_empty_dataset_is_rejected(self, client):
        response = await client.post("/datasets", json={"name": "empty", "items": []})
        assert response.status_code == 422

    async def test_missing_dataset_is_404(self, client):
        response = await client.get(f"/datasets/{uuid.uuid4()}")
        assert response.status_code == 404

    async def test_jsonl_upload_ingests_every_line(self, client):
        jsonl = (
            '{"input": "a", "expected_output": {"x": 1}}\n'
            '{"input": "b", "expected_output": {"x": 2}}\n'
        )
        response = await client.post(
            "/datasets/upload",
            params={"name": "uploaded", "version": "v2"},
            files={"file": ("data.jsonl", jsonl, "application/x-ndjson")},
        )
        assert response.status_code == 201, response.text
        assert len(response.json()["items"]) == 2

    async def test_malformed_jsonl_line_is_reported_with_line_number(self, client):
        jsonl = '{"input": "a", "expected_output": {"x": 1}}\nnot json\n'
        response = await client.post(
            "/datasets/upload",
            params={"name": "bad"},
            files={"file": ("data.jsonl", jsonl, "application/x-ndjson")},
        )
        assert response.status_code == 422
        assert "line 2" in response.json()["detail"]


class TestExperiments:
    async def test_create_returns_configurations(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "Invoice Extraction Benchmark",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "constraints": {"min_quality": 0.95, "max_cost_per_request": 0.03},
                "priority": ["quality", "cost", "latency"],
                "configurations": [
                    config_payload(name="haiku"),
                    config_payload(name="sonnet", model="claude-sonnet-5"),
                ],
            },
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["status"] == "created"
        assert len(body["configurations"]) == 2
        assert body["constraints"]["min_quality"] == 0.95

    async def test_unknown_dataset_is_404(self, client):
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": str(uuid.uuid4()),
                "configurations": [config_payload()],
            },
        )
        assert response.status_code == 404

    async def test_experiment_requires_at_least_one_configuration(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [],
            },
        )
        assert response.status_code == 422

    async def test_unknown_priority_axis_is_rejected(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "priority": ["vibes"],
                "configurations": [config_payload()],
            },
        )
        assert response.status_code == 422

    async def test_listing_returns_created_experiments(self, client):
        dataset_id = await create_dataset(client)
        await client.post(
            "/experiments",
            json={
                "name": "first",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload()],
            },
        )
        response = await client.get("/experiments")
        assert response.status_code == 200
        assert [e["name"] for e in response.json()] == ["first"]


class TestConfigurationValidation:
    async def test_prompt_template_must_reference_input(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload(prompt_template="Extract the invoice.")],
            },
        )
        assert response.status_code == 422
        assert "{input}" in response.text

    async def test_temperature_on_anthropic_is_rejected(self, client):
        # The Anthropic API removed sampling params; accepting one silently
        # would make two different configurations look identical.
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload(temperature=0.7)],
            },
        )
        assert response.status_code == 422
        assert "effort" in response.text

    async def test_effort_on_openai_is_rejected(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [
                    config_payload(provider="openai", model="gpt-4o-mini", effort="high")
                ],
            },
        )
        assert response.status_code == 422
        assert "temperature" in response.text

    async def test_unknown_effort_level_is_rejected(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload(effort="turbo")],
            },
        )
        assert response.status_code == 422

    async def test_json_output_is_rejected_for_non_extraction_tasks(self, client):
        # Those evaluators read the model's text; a JSON configuration would be
        # compared as raw syntax and score near zero however good the answer is.
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "classification",
                "dataset_id": dataset_id,
                "configurations": [config_payload(output_format="json")],
            },
        )
        assert response.status_code == 422
        assert "does not apply" in response.text

    async def test_json_output_is_still_allowed_for_extraction(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload(output_format="json")],
            },
        )
        assert response.status_code == 201

    async def test_text_output_is_allowed_for_every_task(self, client):
        dataset_id = await create_dataset(client)
        for task in ("classification", "generation", "question_answering"):
            response = await client.post(
                "/experiments",
                json={
                    "name": task,
                    "task_type": task,
                    "dataset_id": dataset_id,
                    "configurations": [config_payload(output_format="text")],
                },
            )
            assert response.status_code == 201, response.text

    async def test_valid_effort_is_accepted(self, client):
        dataset_id = await create_dataset(client)
        response = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload(effort="low")],
            },
        )
        assert response.status_code == 201
        assert response.json()["configurations"][0]["effort"] == "low"


class TestResults:
    async def test_results_before_a_run_are_empty_not_an_error(self, client):
        dataset_id = await create_dataset(client)
        created = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload()],
            },
        )
        experiment_id = created.json()["id"]

        response = await client.get(f"/experiments/{experiment_id}/results")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "created"
        assert body["metrics"] == []
        assert body["recommendation"] is None

    async def test_failures_before_a_run_are_empty(self, client):
        dataset_id = await create_dataset(client)
        created = await client.post(
            "/experiments",
            json={
                "name": "x",
                "task_type": "extraction",
                "dataset_id": dataset_id,
                "configurations": [config_payload()],
            },
        )
        response = await client.get(f"/experiments/{created.json()['id']}/failures")
        assert response.status_code == 200
        assert response.json() == []

    async def test_results_for_unknown_experiment_is_404(self, client):
        response = await client.get(f"/experiments/{uuid.uuid4()}/results")
        assert response.status_code == 404
