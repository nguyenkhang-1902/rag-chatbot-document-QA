import yaml


def test_docker_compose_defines_only_api_and_ui_services():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert set(config["services"].keys()) == {"api", "ui"}
    assert "ollama" not in config["services"]


def test_api_service_configured_for_host_ollama():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    api_env = config["services"]["api"]["environment"]
    assert "OLLAMA_BASE_URL=http://host.docker.internal:11434" in api_env
    assert config["services"]["api"]["extra_hosts"] == ["host.docker.internal:host-gateway"]


def test_ui_service_points_to_api_service():
    with open("docker-compose.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    assert config["services"]["ui"]["environment"] == ["API_URL=http://api:8000"]
    assert config["services"]["ui"]["depends_on"] == ["api"]


def test_dockerfile_api_installs_slim_api_requirements():
    with open("docker/Dockerfile.api", encoding="utf-8") as f:
        content = f.read()
    assert "requirements/api.txt" in content
    assert "COPY requirements/base.txt" not in content
    assert "-r base.txt" not in content


def test_dockerfile_ui_installs_slim_ui_requirements_only():
    with open("docker/Dockerfile.ui", encoding="utf-8") as f:
        content = f.read()
    assert "requirements/ui.txt" in content
    assert "COPY requirements/base.txt" not in content
    assert "-r base.txt" not in content

    with open("requirements/ui.txt", encoding="utf-8") as f:
        ui_reqs = f.read()
    assert "torch" not in ui_reqs
    assert "chromadb" not in ui_reqs
    assert "sentence-transformers" not in ui_reqs
