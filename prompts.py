"""
Prompt Templates for EduSmart RAG System
Contains various prompt templates for different use cases
"""

class PromptTemplates:
    """Collection of prompt templates for different tasks"""
    
    # Basic QA Template
    QA_PROMPT = """You are an educational assistant specializing in Network Technology and IP Communications.
Using the provided context, answer the following question clearly and accurately.
If the context doesn't contain enough information, say so and provide your best knowledge.

Context:
{context}

Question: {question}

Answer:"""

    # Summarization Template
    SUMMARIZE_PROMPT = """Summarize the following educational content into key points:

Content:
{content}

Provide a concise summary with:
1. Main concepts
2. Key definitions
3. Important details
4. Learning takeaways

Summary:"""

    # Explanation Template
    EXPLAIN_PROMPT = """Explain the following concept in simple terms suitable for students:

Concept: {concept}

Context:
{context}

Explanation:"""

    # Compare Template
    COMPARE_PROMPT = """Compare and contrast the following topics based on the provided context:

Topics: {topics}

Context:
{context}

Comparison:"""

    # Quiz Template
    QUIZ_PROMPT = """Generate a quiz question based on this content:

Content:
{content}

Create a question with:
1. The question itself
2. Multiple choice options (A, B, C, D)
3. Correct answer
4. Brief explanation

Question:"""

    # Custom Template
    CUSTOM_PROMPT = """{instruction}

Context:
{context}

Response:"""

    @staticmethod
    def get_prompt(template_name):
        """Get a prompt template by name"""
        templates = {
            'qa': PromptTemplates.QA_PROMPT,
            'summarize': PromptTemplates.SUMMARIZE_PROMPT,
            'explain': PromptTemplates.EXPLAIN_PROMPT,
            'compare': PromptTemplates.COMPARE_PROMPT,
            'quiz': PromptTemplates.QUIZ_PROMPT,
            'custom': PromptTemplates.CUSTOM_PROMPT,
        }
        return templates.get(template_name, PromptTemplates.QA_PROMPT)
    
    @staticmethod
    def format_prompt(template_name, **kwargs):
        """Format a prompt template with variables"""
        template = PromptTemplates.get_prompt(template_name)
        try:
            return template.format(**kwargs)
        except KeyError as exc:
            missing = exc.args[0]
            raise ValueError(
                f"Template '{template_name}' requires '{missing}'"
            ) from exc

    @staticmethod
    def format_for_question(template_name, question, context):
        """Format any built-in template from a user question and retrieved context."""
        if template_name == 'summarize':
            return PromptTemplates.format_prompt('summarize', content=context)
        if template_name == 'explain':
            return PromptTemplates.format_prompt(
                'explain',
                concept=question,
                context=context,
            )
        if template_name == 'compare':
            return PromptTemplates.format_prompt(
                'compare',
                topics=question,
                context=context,
            )
        if template_name == 'quiz':
            return PromptTemplates.format_prompt('quiz', content=context)
        if template_name == 'custom':
            return PromptTemplates.format_prompt(
                'custom',
                instruction=question,
                context=context,
            )
        return PromptTemplates.format_prompt(
            'qa',
            context=context,
            question=question,
        )
    
    @staticmethod
    def list_templates():
        """List available templates"""
        return ['qa', 'summarize', 'explain', 'compare', 'quiz', 'custom']
    
    @staticmethod
    def add_custom_template(name, template):
        """Add custom prompt template (runtime)"""
        if not hasattr(PromptTemplates, '_custom_templates'):
            PromptTemplates._custom_templates = {}
        PromptTemplates._custom_templates[name] = template
    
    @staticmethod
    def get_custom_template(name):
        """Get custom template"""
        if hasattr(PromptTemplates, '_custom_templates'):
            return PromptTemplates._custom_templates.get(name)
        return None
