"""
Prompt Service for loading analysis prompts.
"""
import logging
from pathlib import Path
from app.config import settings

logger = logging.getLogger(__name__)


class PromptService:
    def __init__(self):
        """Initialize prompt service"""
        self.prompts_dir = Path(settings.PROMPTS_DIR)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Prompt service initialized with directory: {self.prompts_dir}")
    
    def load_prompt(self, prompt_name: str) -> str:
        """Load prompt from text file"""
        try:
            prompt_file = self.prompts_dir / f"{prompt_name}.txt"
            if prompt_file.exists():
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    return f.read()
            else:
                logger.warning(f"Prompt file not found: {prompt_file}")
                return ""
        except Exception as e:
            logger.error(f"Error loading prompt {prompt_name}: {str(e)}")
            return ""


prompt_service = PromptService()
