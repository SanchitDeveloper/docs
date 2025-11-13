from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from typing import Dict, List
import json
from datetime import datetime
import uuid
from app.core.config import settings
from app.models.schemas import CoverLetterSection, CoverLetterResponse, RegenerationMode
from app.services.analyzer import RequirementAnalyzer
from app.services.vector_store import VectorStoreService

class CoverLetterGenerator:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.7,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        self.humanized_llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.9,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        self.analyzer = RequirementAnalyzer()
        self.vector_store = VectorStoreService()
    
    def _get_section_prompts(self, humanized: bool = False) -> Dict[str, str]:
        """Get prompts for different sections"""
        base_style = "Write in a natural, human-like tone with slight imperfections. Avoid robotic language." if humanized else "Write professionally and clearly."
        
        return {
            "personal_touch": f"""Write a brief, warm personal introduction that establishes you as a real person with genuine interest. {base_style}""",
            "introduction": f"""Write a professional introduction that shows understanding of the project. {base_style}""",
            "friendly_greeting": f"""Write a friendly, conversational greeting that builds rapport. {base_style}""",
            "understanding": f"""Demonstrate clear understanding of the client's needs and goals. {base_style}""",
            "key_points": f"""Highlight the most important aspects of the project and how you'll address them. {base_style}""",
            "technical_approach": f"""Explain your technical approach and methodology for this project. {base_style}""",
            "relevant_experience": f"""Share relevant past experience and similar projects you've completed. {base_style}""",
            "clarifications": f"""List any questions or points that need clarification. {base_style}""",
            "questions": f"""Ask thoughtful questions to better understand the project. {base_style}""",
            "timeline": f"""Provide a realistic timeline and availability. {base_style}""",
            "call_to_action": f"""End with a clear call to action and next steps. {base_style}"""
        }
    
    async def generate_section(self, section_name: str, requirement: str, context: str, humanized: bool = False) -> str:
        """Generate a single section of the cover letter"""
        section_prompts = self._get_section_prompts(humanized)
        section_instruction = section_prompts.get(section_name, "Write this section professionally.")
        
        llm = self.humanized_llm if humanized else self.llm
        
        prompt = PromptTemplate(
            input_variables=["requirement", "context", "instruction"],
            template="""You are writing a cover letter section for a WordPress/e-commerce project proposal.

Client Requirement:
{requirement}

Relevant Past Experience:
{context}

Section Instruction:
{instruction}

Write this section (2-4 sentences):"""
        )
        
        chain = LLMChain(llm=llm, prompt=prompt)
        result = await chain.ainvoke({
            "requirement": requirement,
            "context": context,
            "instruction": section_instruction
        })
        
        return result["text"].strip()
    
    async def generate_cover_letter(self, requirement: str, context_data: Dict = None) -> CoverLetterResponse:
        """Generate complete cover letter"""
        # Analyze requirement
        analysis = await self.analyzer.analyze(requirement)
        
        # Get relevant context from vector store
        relevant_context = await self.vector_store.get_relevant_context(requirement)
        
        # Determine if humanized mode needed
        humanized = analysis.ai_keywords_found
        
        # Generate sections
        sections = []
        for idx, section_name in enumerate(analysis.suggested_sections):
            content = await self.generate_section(
                section_name, 
                requirement, 
                relevant_context,
                humanized
            )
            
            sections.append(CoverLetterSection(
                title=section_name.replace('_', ' ').title(),
                content=content,
                order=idx
            ))
        
        # Create structured output
        structured_output = {
            "analysis": {
                "tone": analysis.tone,
                "complexity": analysis.complexity,
                "key_requirements": analysis.key_requirements,
                "unclear_points": analysis.unclear_points
            },
            "sections": [
                {
                    "title": s.title,
                    "content": s.content,
                    "order": s.order
                } for s in sections
            ]
        }
        
        # Create UI output
        ui_output = "\n\n".join([f"**{s.title}**\n{s.content}" for s in sections])
        
        proposal_id = str(uuid.uuid4())
        
        return CoverLetterResponse(
            id=proposal_id,
            sections=sections,
            tone_detected=analysis.tone,
            ai_keywords_detected=analysis.ai_keywords_found,
            humanized_mode=humanized,
            structured_output=structured_output,
            ui_output=ui_output,
            created_at=datetime.now()
        )
    
    async def regenerate_cover_letter(self, original_requirement: str, mode: RegenerationMode, feedback: str = None) -> CoverLetterResponse:
        """Regenerate cover letter with different mode"""
        # Adjust temperature and instructions based on mode
        if mode == RegenerationMode.CREATIVE:
            self.llm.temperature = 0.9
            mode_instruction = "Be more creative, persuasive, and conversational."
        elif mode == RegenerationMode.CONCISE:
            self.llm.temperature = 0.5
            mode_instruction = "Be concise, direct, and professional. Keep it brief."
        else:  # TECHNICAL
            self.llm.temperature = 0.6
            mode_instruction = "Be detailed and technical. Focus on technical approach and methodology."
        
        # Add feedback to requirement if provided
        enhanced_requirement = original_requirement
        if feedback:
            enhanced_requirement += f"\n\nAdditional feedback: {feedback}"
        
        # Generate with mode-specific adjustments
        result = await self.generate_cover_letter(enhanced_requirement)
        
        # Reset temperature
        self.llm.temperature = 0.7
        
        return result
