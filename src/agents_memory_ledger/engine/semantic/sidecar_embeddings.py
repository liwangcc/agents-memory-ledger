"""Use the sidecar as a stateless encoder while Holographic owns each profile's vectors."""
import json
import os
import urllib.request


def embedder_for(base, settings):
    class SidecarEmbedder(base.Embedder):
        def _wire_request(self, batch):
            return urllib.request.Request(
                settings.url.rstrip("/") + "/embed",
                data=json.dumps({"texts": batch}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Hermes-Pid": str(os.getpid())},
                method="POST",
            )

        def _decode_vectors(self, raw, count):
            value = json.loads(raw)
            vectors = value.get("vectors") if isinstance(value, dict) else None
            if not isinstance(vectors, list):
                raise ValueError("the sidecar did not return vectors")
            return base._vectors({"data": [{"embedding": vector} for vector in vectors]}, count, settings.dimensions)

    return SidecarEmbedder(settings, environ={})
