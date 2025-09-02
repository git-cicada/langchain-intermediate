from typing import List, Dict, Any
from pydantic import BaseModel, Field


# class Summary(BaseModel):
#     summary: str = Field(description="summary")
#     facts: List[str] = Field(description="interesting facts about them")

#     def to_dict(self) -> Dict[str, Any]:
#         return {"summary": self.summary, "facts": self.facts}
    

class Summary(BaseModel):
    person_name: str = Field(description="Name and identity of the person")
    summary: str = Field(description="Brief summary of the person's professional background")
    facts: List[str] = Field(description="Two interesting facts about the person")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_name": self.person_name,
            "summary": self.summary, 
            "facts": self.facts
        }