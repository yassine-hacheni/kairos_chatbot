"""Offline ingestion: python ingest_cli.py file1.pdf file2.txt ..."""
import sys
import yaml
from kairos.bricks.embed import embed_registry
from kairos.bricks.retrieve import retrieve_registry
from kairos.bricks.ingest.engine import IngestEngine

with open("config.yaml") as f:
    CONFIG = yaml.safe_load(f)["bricks"]

embed = embed_registry.create(CONFIG["kairos-embed"]["impl"], **CONFIG["kairos-embed"]["params"])
retrieve = retrieve_registry.create(CONFIG["kairos-retrieve"]["impl"], **CONFIG["kairos-retrieve"]["params"])
engine = IngestEngine(embed, retrieve, chunk_size=CONFIG["kairos-ingest"]["chunk_size"],
                       chunk_overlap=CONFIG["kairos-ingest"]["chunk_overlap"])

if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        print("Usage: python ingest_cli.py file1.pdf file2.txt ...")
        sys.exit(1)
    result = engine.run(paths)
    print(result)
