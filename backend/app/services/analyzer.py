from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from typing import Dict, List
import re
from app.core.config import settings
from app.models.schemas import AnalysisResult

class RequirementAnalyzer:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=0.3,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        self.ai_keywords = [
            r'\bno ai\b', r'\bno chatgpt\b', r'\bhuman only\b', 
            r'\bhuman written\b', r'\bno artificial intelligence\b',
            r'\bno gpt\b', r'\bmanual work\b', r'\breal person\b',
            r'\bnot ai\b', r'\bai free\b'
        ]
    
    def detect_ai_keywords(self, text: str) -> bool:
        """Detect anti-AI keywords in client requirements"""
        text_lower = text.lower()
        for pattern in self.ai_keywords:
            if re.search(pattern, text_lower):
                return True
        return False
    
    async def analyze_tone(self, text: str) -> str:
        """Analyze the tone of client requirement"""
        prompt = PromptTemplate(
            input_variables=["text"],
            template="""Analyze the tone and communication style of this client requirement.
            
Client Requirement:
{text}

Classify the tone as one of: formal, casual, urgent, friendly, technical, brief, detailed, collaborative

Return only the tone classification word."""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        result = await chain.ainvoke({"text": text})
        return result["text"].strip().lower()
    
    async def extract_requirements(self, text: str) -> List[str]:
        """Extract key requirements from text"""
        prompt = PromptTemplate(
            input_variables=["text"],
            template="""Extract the key technical requirements and project goals from this client requirement.

Client Requirement:
{text}

List the main requirements as bullet points. Be specific and technical."""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        result = await chain.ainvoke({"text": text})
        
        requirements = [line.strip('- ').strip() for line in result["text"].split('\n') if line.strip()]
        return requirements
    
    async def identify_unclear_points(self, text: str) -> List[str]:
        """Identify unclear or missing information"""
        prompt = PromptTemplate(
            input_variables=["text"],
            template="""Analyze this client requirement and identify any unclear points, missing information, or areas that need clarification.

Client Requirement:
{text}

List unclear points as bullet points. If everything is clear, return "None"."""
        )
        
        chain = LLMChain(llm=self.llm, prompt=prompt)
        result = await chain.ainvoke({"text": text})
        
        unclear = [line.strip('- ').strip() for line in result["text"].split('\n') if line.strip() and line.lower() != "none"]
        return unclear
    
    async def determine_complexity(self, text: str) -> str:
        """Determine project complexity"""
        word_count = len(text.split())
        
        if word_count < 50:
            return "simple"
        elif word_count < 150:
            return "moderate"
        else:
            return "complex"
    
    async def suggest_sections(self, tone: str, complexity: str, ai_keywords_found: bool) -> List[str]:
        """Suggest cover letter sections based on analysis"""
        sections = []
        
        if tone in ["brief", "urgent"]:
            sections = ["relevant_experience", "key_points", "timeline", "call_to_action"]
        elif tone in ["detailed", "technical"]:
            sections = ["introduction", "key_points", "technical_approach", "relevant_experience", "clarifications", "call_to_action"]
        elif tone in ["friendly", "collaborative"]:
            sections = ["friendly_greeting", "understanding", "relevant_experience", "questions", "call_to_action"]
        else:
            sections = ["introduction", "key_points", "relevant_experience", "call_to_action"]
        
        if ai_keywords_found:
            sections.insert(0, "personal_touch")
        
        return sections
    
    async def analyze(self, text: str) -> AnalysisResult:
        """Complete analysis of client requirement"""
        ai_keywords_found = self.detect_ai_keywords(text)
        tone = await self.analyze_tone(text)
        complexity = await self.determine_complexity(text)
        requirements = await self.extract_requirements(text)
        unclear_points = await self.identify_unclear_points(text)
        suggested_sections = await self.suggest_sections(tone, complexity, ai_keywords_found)
        
        return AnalysisResult(
            tone=tone,
            complexity=complexity,
            key_requirements=requirements,
            unclear_points=unclear_points,
            ai_keywords_found=ai_keywords_found,
            suggested_sections=suggested_sections
        )
