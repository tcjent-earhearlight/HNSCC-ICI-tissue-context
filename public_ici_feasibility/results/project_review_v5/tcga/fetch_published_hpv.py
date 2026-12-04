"""Bounded download of published TCGA molecular HPV calls; never gate main work."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "sources"
SOURCE.mkdir(exist_ok=True)
BASE = "public/hnsc_tcga_pub/"
record = {"publication": "TCGA Network, Nature 2015, doi:10.1038/nature14129",
          "publication_url": "https://www.nature.com/articles/nature14129",
          "provider": "cBioPortal datahub publication-specific TCGA release",
          "method": "Published RNA-seq HPV classification; not locally re-called; separate from p16 and ISH",
          "retrieved_utc": datetime.now(timezone.utc).isoformat(), "attempted": True}
try:
    api = "https://api.github.com/repos/cBioPortal/datahub/commits?path=" + BASE + "data_clinical_patient.txt&per_page=1"
    request = urllib.request.Request(api, headers={"User-Agent": "TCGA-V5-reproducibility"})
    commit = json.loads(urllib.request.urlopen(request, timeout=30).read())[0]["sha"]
    record["git_commit"] = commit
    for filename, host in [("data_clinical_patient.txt", "media.githubusercontent.com/media"),
                           ("meta_study.txt", "raw.githubusercontent.com")]:
        url = f"https://{host}/cBioPortal/datahub/{commit}/{BASE}{filename}"
        content = urllib.request.urlopen(url, timeout=30).read()
        (SOURCE / filename).write_bytes(content)
        record[filename] = {"url": url, "sha256": hashlib.sha256(content).hexdigest()}
    data = pd.read_csv(SOURCE / "data_clinical_patient.txt", sep="\t", comment="#")
    assert len(data) == 279 and data.PATIENT_ID.is_unique
    assert data.HPV_STATUS.value_counts().to_dict() == {"HPV-": 243, "HPV+": 36}
    assert "25631445" in (SOURCE / "meta_study.txt").read_text()
    record.update(status="retrieved_and_validated", published_n=279, positive=36, negative=243)
except Exception as error:
    record.update(status="unavailable", error=repr(error))
(OUT / "hpv_annotation_attempt.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
