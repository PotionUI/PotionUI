import logging
import os
from typing import Any, Dict, Optional

from src.pipelines.outputs import VectorGenerationOutput
from src.features.generation.handlers.base_handler import BaseGenerationOutputHandler
from src.features.generation.output_types import OutputTypeSpec, SerializeContext, output_type_registry
from src.features.generation.records import File
from src.features.generation.repository import generation_repo
from src.features.generation.temp_source_tracker import temp_source_tracker
from src.platform.filesystem.vector_formats import MAX_SVG_DIMENSION, InvalidSvgError, vector_format_registry

logger = logging.getLogger(__name__)

VECTOR_FILE_TYPE = 'VECTOR'
VECTOR_EXTENSION = '.svg'


class VectorGenerationOutputHandler(BaseGenerationOutputHandler):

    def handle(self, output: VectorGenerationOutput) -> Dict[str, Any]:
        metadata = {
            'handler': 'VectorGenerationOutputHandler',
            'processed': True,
            'temporary': output.temporary,
            'saved_path': None,
            'file_record': None
        }

        try:
            if not output.svg:
                if not output.temporary:
                    logger.warning("Vector output carries no SVG")
                    metadata['processed'] = False
                    metadata['save_error'] = "Empty SVG"
                return metadata

            vector_format = vector_format_registry.get(VECTOR_EXTENSION)
            try:
                if vector_format.sanitize_with_report is not None:
                    sanitized, report = vector_format.sanitize_with_report(output.svg)
                else:
                    sanitized, report = vector_format.sanitize(output.svg), None
                info = vector_format.probe(sanitized)
            except InvalidSvgError as e:
                output.svg = None
                if output.temporary:
                    logger.warning(f"Dropping invalid temporary SVG preview: {e}")
                else:
                    logger.error(f"Refusing to store invalid SVG: {e}")
                metadata['processed'] = False
                metadata['save_error'] = f"Invalid SVG: {e}"
                return metadata

            if report is not None and (report.removed or report.inlined_style_rules):
                logger.info(
                    "SVG sanitized: removed %d elements, %d attributes, %d style declarations, "
                    "%d style rules; inlined %d style rules",
                    report.removed_elements,
                    report.removed_attributes,
                    report.removed_declarations,
                    report.removed_style_rules,
                    report.inlined_style_rules,
                )
                metadata['sanitizer_removed'] = report.removed

            output.svg = sanitized
            if output.width is None:
                output.width = info.width
            if output.height is None:
                output.height = info.height
            if output.view_box is None:
                output.view_box = info.view_box

            saved_path = self._save_vector_file(output, sanitized.encode('utf-8'))
            file_record = None
            if saved_path and not output.temporary:
                file_record = self._create_file_record(output, saved_path)
                if file_record is None:
                    self._delete_orphan(saved_path)
                    saved_path = None

            if saved_path:
                metadata['saved_path'] = saved_path
                output._saved_path = saved_path
                if file_record:
                    metadata['file_record'] = {
                        'id': file_record.id,
                        'filename': os.path.basename(file_record.file_path),
                        'file_path': file_record.file_path,
                        'file_size': file_record.file_size
                    }
            elif not output.temporary:
                logger.warning("Failed to save SVG")
                metadata['processed'] = False
                metadata['save_error'] = "Failed to save SVG"

        except Exception as e:
            logger.error(f"Error handling VectorGenerationOutput: {str(e)}")
            metadata['processed'] = False
            metadata['error'] = str(e)

        return metadata

    def _save_vector_file(self, output: VectorGenerationOutput, data: bytes) -> Optional[str]:
        try:
            from src.platform.filesystem.file_store import FileStore

            file_service = FileStore(self._resolve_storage_dir(), storage_driver=self._resolve_storage_driver())

            if output.temporary:
                storage_type = 'tmp'
                prefix = f"tmp_vector_{self.generation_id}" if self.generation_id else "tmp_vector"
            else:
                storage_type = 'generations'
                self.image_counter += 1
                prefix = str(self.image_counter)

            full_path, file_metadata = file_service.save_file(
                generation_id=self.generation_id if not output.temporary else None,
                file_data=data,
                extension=VECTOR_EXTENSION.lstrip('.'),
                prefix=prefix,
                storage_type=storage_type,
                is_temporary=output.temporary
            )

            if full_path and file_metadata:
                if output.temporary:
                    temp_source_tracker.register_storage_tmp(self.generation_id, full_path, file_service.tmp_dir)
                return file_metadata['file_path']

            logger.error("Failed to save SVG file")
            return None

        except Exception as e:
            logger.error(f"Error saving SVG file: {str(e)}")
            return None

    def _delete_orphan(self, saved_path: str) -> None:
        try:
            self._resolve_storage_driver().delete(saved_path)
        except Exception as e:
            logger.error(f"Error deleting unrecorded SVG file {saved_path}: {str(e)}")

    def _create_file_record(self, output: VectorGenerationOutput, saved_path: str) -> Optional[File]:
        try:
            file_size = self._resolve_storage_driver().size(saved_path) or 0

            file_record = File(
                file_path=saved_path,
                file_type=VECTOR_FILE_TYPE,
                user_id=self.user_id,
                file_size=file_size,
                pipe_name=getattr(output, 'pipe_name', None),
                is_final=not output.temporary,
                is_derived=bool(getattr(output, 'derived', False)),
                width=_rounded(output.width),
                height=_rounded(output.height),
            )

            return generation_repo.add_file(self.generation_id, file_record)

        except Exception as e:
            logger.error(f"Error creating SVG file record: {str(e)}")
            return None


def _rounded(value: Optional[float]) -> Optional[int]:
    if value is None or not 0 < value <= MAX_SVG_DIMENSION:
        return None
    return int(round(value))


def vector_api_path(output: VectorGenerationOutput, generation_id: str) -> Optional[str]:
    saved_path = getattr(output, '_saved_path', None)
    if not saved_path:
        return None

    filename = os.path.basename(str(saved_path))
    if getattr(output, 'temporary', True):
        return f"/api/media/tmp/{filename}"
    return f"/api/media/generations/{generation_id}/{filename}"


def vector_payload(output: VectorGenerationOutput) -> Dict[str, Any]:
    view_box = getattr(output, 'view_box', None)
    return {
        'file_type': 'vector',
        'vector_format': VECTOR_EXTENSION.lstrip('.'),
        'temporary': getattr(output, 'temporary', True),
        'derived': bool(getattr(output, 'derived', False)),
        'seed': getattr(output, 'seed', None),
        'width': getattr(output, 'width', None),
        'height': getattr(output, 'height', None),
        'view_box': list(view_box) if view_box else None,
    }


def serialize_vector_output(output: VectorGenerationOutput, ctx: SerializeContext) -> Dict[str, Any]:
    result = vector_payload(output)

    try:
        path = vector_api_path(output, ctx.generation_id)
        if path:
            result['path'] = path
            result['vector_name'] = os.path.basename(path)
    except Exception as e:
        logger.error(f"Failed to serialize SVG path: {str(e)}")

    return result


output_type_registry.register(OutputTypeSpec(
    output_cls=VectorGenerationOutput,
    key='vector',
    message_type='workbench_update',
    serializer=serialize_vector_output,
    handler_cls=VectorGenerationOutputHandler,
))
