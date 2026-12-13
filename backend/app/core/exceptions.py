"""Consistent application exceptions and HTTP error handlers."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_logger, request_id_ctx

logger = get_logger(__name__)


class DocuMindError(Exception):
    """Base domain exception mapped to a structured JSON error payload."""

    def __init__(
        self,
        message: str,
        code: str = "INTERNAL_ERROR",
        status_code: int = 500,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class DocumentValidationError(DocuMindError):
    def __init__(self, message: str, code: str = "INVALID_DOCUMENT", details: dict | None = None):
        super().__init__(message=message, code=code, status_code=400, details=details)


class DuplicateDocumentError(DocuMindError):
    def __init__(self, document_id: str, filename: str):
        super().__init__(
            message=f"Duplicate document detected (matches existing '{filename}')",
            code="DUPLICATE_DOCUMENT",
            status_code=409,
            details={"existing_document_id": document_id, "existing_filename": filename},
        )


class ResourceNotFoundError(DocuMindError):
    def __init__(self, resource: str, resource_id: str):
        super().__init__(
            message=f"{resource} '{resource_id}' not found",
            code="NOT_FOUND",
            status_code=404,
            details={"resource": resource, "id": resource_id},
        )


class ScannedPDFError(DocuMindError):
    def __init__(self, filename: str, page_count: int):
        super().__init__(
            message=(
                f"'{filename}' appears to be a scanned/image-only PDF ({page_count} pages, "
                "near-zero selectable text) and OCR is disabled. Enable ENABLE_OCR=true or "
                "upload a text-searchable PDF."
            ),
            code="SCANNED_PDF_NO_OCR",
            status_code=422,
            details={"filename": filename, "page_count": page_count},
        )


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DocuMindError)
    async def handle_domain_error(request: Request, exc: DocuMindError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "request_id": request_id_ctx.get("-"),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": {"errors": exc.errors()},
                    "request_id": request_id_ctx.get("-"),
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected internal error occurred.",
                    "details": {},
                    "request_id": request_id_ctx.get("-"),
                }
            },
        )
