from dataclasses import dataclass
import math

@dataclass
class DocumentStats:
	document_count: int
	total_terms: int
	average_length: float

	@classmethod
	def from_index(cls, index):
		lengths = list(index.documents.values())
		return cls(len(lengths), sum(lengths), sum(lengths) / len(lengths) if lengths else 0.0)

	def idf(self, document_frequency: int) -> float:
		return math.log((self.document_count + 1) / (document_frequency + 1)) + 1.0
