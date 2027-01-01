"""FastAPI application factory and entrypoint."""

import os

from fastapi import FastAPI

from app import __version__
from app.backends import load_custom_backends
from app.catalog import load_catalog
from app.config import settings
from app.manager import ModelManager
from app.routers import catalog as catalog_router
from app.routers import interrogate as interrogate_router
from app.routers import kaloscope as kaloscope_router
from app.schemas import HealthResponse


def create_app() -> FastAPI:
    # Make HF hosting/cache/token settings visible to imgutils, timm and hf_hub.
    settings.apply_hf_env()

    if settings.custom_backends_dir is not None:
        loaded_families = load_custom_backends(settings.custom_backends_dir)
        if loaded_families:
            print(
                "Loaded custom backend families: " + ", ".join(loaded_families),
                flush=True,
            )

    catalog = load_catalog(
        settings.catalog_path,
        settings.enabled_models,
        extra_paths=settings.extra_models_paths,
    )
    manager = ModelManager(catalog)

    app = FastAPI(title="LAN Image Interrogator", version=__version__)
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.manager = manager

    app.include_router(interrogate_router.router)
    app.include_router(catalog_router.router)
    app.include_router(kaloscope_router.router)

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        # GIT_SHA is baked in at image build time (see Dockerfile).
        return HealthResponse(version=__version__, git_sha=os.environ.get("GIT_SHA") or None)

    print(
        "localtagger ready. Enabled models: "
        + ", ".join(spec.id for spec in catalog.specs)
    )
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
