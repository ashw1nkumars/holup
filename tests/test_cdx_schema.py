from cdx_schema import schema_errors, spdx_ids


def test_the_vendored_schema_loads_and_checks_documents() -> None:
    good = {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1}
    assert schema_errors(good) == []
    assert schema_errors({**good, "specVersion": 7})


def test_license_ids_are_checked_against_the_vendored_spdx_list() -> None:
    def bom(license_id: str) -> dict:
        component = {
            "type": "machine-learning-model",
            "name": "m",
            "licenses": [{"license": {"id": license_id}}],
        }
        return {"bomFormat": "CycloneDX", "specVersion": "1.6", "components": [component]}

    assert schema_errors(bom("Apache-2.0")) == []
    assert schema_errors(bom("apache-2.0"))  # case-sensitive
    assert "MIT" in spdx_ids()
