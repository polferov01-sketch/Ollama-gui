"""Единый контекст ссылок на инфраструктурные объекты приложения."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeContext:
    settings_store: object
    settings_update_service: object
    settings: dict
    database: object
    ollama_client: object
    knowledge_service: object
    knowledge_retriever: object
    document_extractor: object
    document_processor: object
    chat_context_builder: object
    answer_verifier: object
    answer_verification_manager: object
    document_analyzer: object

    def initialize_database(
        self, *, extract_identifiers, make_doc_summary,
        compact_sources, default_embed_model,
    ):
        """Инициализирует существующий менеджер БД."""
        return self.database.initialize(
            extract_identifiers, make_doc_summary, compact_sources,
            self.settings.get("embed_model", default_embed_model),
            default_embed_model,
        )
