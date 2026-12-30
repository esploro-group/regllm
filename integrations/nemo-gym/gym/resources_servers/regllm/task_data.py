# SPDX-FileCopyrightText: Copyright (c) 2026 Skelf Research Limited
# SPDX-License-Identifier: MIT
"""Task-data schema for the regllm server.

``task_type``, ``reference``, ``citations``, ``labels``, ``expected_label`` and
``citation_jurisdictions`` are the fields ``verify()`` reads; they mirror ``RegllmRunRequest``
(app.py). ``record_id`` and ``citation_hashes`` trace a row back to the regllm record and the exact
provision text it was built from; nothing reads them.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_type: str = Field(
        description=(
            "regllm task type: 'qa', 'definition', 'compliance_check' or 'comparison'. Only "
            "'compliance_check' rows whose reference opens with Yes or No, or that have labels and "
            "expected_label, are scored on the verdict."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    reference: str = Field(
        description="Reference answer quoting the provision; the reply is scored on recall of its content words.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    citations: List[str] = Field(
        description="Provision ids the reply must name, such as '17 CFR 240.10b-5'.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    labels: Optional[List[str]] = Field(
        default=None,
        description="Allowed verdict labels for a labelled compliance check.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_label: Optional[str] = Field(
        default=None,
        description="Expected verdict label for a labelled compliance check.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    citation_jurisdictions: Optional[Dict[str, str]] = Field(
        default=None,
        description="Jurisdiction for each citation when citations span jurisdictions.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    record_id: Optional[str] = Field(
        default=None,
        description="Id of the regllm record the row was built from; provenance only.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    citation_hashes: Optional[Dict[str, str]] = Field(
        default=None,
        description="SHA-256 of each cited provision's source text, keyed by citation; provenance only.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
