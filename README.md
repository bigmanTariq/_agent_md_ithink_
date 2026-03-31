# LLM Determinism & FinOps Guide

A comprehensive guide understanding the non-deterministic nature of Large Language Models and how FinOps practices can help manage AI/ML infrastructure costs effectively.

---

## Table of Contents

1. [LLM Determinism & Non-Deterministic Behavior](#1-llm-determinism--non-deterministic-behavior)
   - [What is Determinism in LLMs?](#what-is-determinism-in-llms)
   - [Sources of Non-Determinism](#sources-of-non-determinism)
   - [Temperature and Sampling](#temperature-and-sampling)
   - [Managing Non-Determinism](#managing-non-determinism)
   - [Testing Strategies](#testing-strategies)
2. [FinOps for AI/ML](#2-finops-for-aiml)
   - [What is FinOps?](#what-is-finops)
   - [AI/ML Cost Drivers](#aiml-cost-drivers)
   - [Cost Optimization Strategies](#cost-optimization-strategies)
   - [LLM Cost Management](#llm-cost-management)
   - [Tools & Best Practices](#tools--best-practices)
3. [Integration: Cost-Aware LLM Operations](#3-integration-cost-aware-llm-operations)
4. [References & Resources](#4-references--resources)

---

## 1. LLM Determinism & Non-Deterministic Behavior

### What is Determinism in LLMs?

**Determinism** in computing refers to the property where the same input always produces the same output. Traditional software is deterministic—you run the same code with the same inputs, you get identical results every time.

**Large Language Models challenge this assumption.** Even with identical prompts, LLMs can produce different outputs due to their probabilistic nature.

```
Deterministic System:  Input A → [Process] → Output X (always)
LLM System:           Input A → [Process] → Output X, Y, or Z (probabilistic)
```

### Sources of Non-Determinism

#### 1. **Temperature & Sampling Parameters**

| Parameter | Range | Effect |
|-----------|-------|--------|
| `temperature` | 0.0 - 2.0 | Controls randomness (0 = deterministic, >0 = creative) |
| `top_p` | 0.0 - 1.0 | Nucleus sampling threshold |
| `top_k` | 1 - ∞ | Limits vocabulary to top K tokens |
| `seed` | Integer | Reproducibility anchor (when supported) |

```python
# Example: Temperature effects
import openai

# Deterministic (greedy decoding)
response = openai.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Say hello"}],
    temperature=0.0  # Most deterministic
)

# Creative/Non-deterministic
response = openai.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Write a poem"}],
    temperature=0.9  # High randomness
)
```

#### 2. **Model Architecture Factors**

- **Softmax Numerical Precision**: Floating-point operations can vary slightly across hardware
- **Attention Mechanisms**: Different attention patterns can lead to divergent outputs
- **Tokenization Edge Cases**: Subword tokenization can produce different splits

#### 3. **Infrastructure Variability**

| Factor | Impact |
|--------|--------|
| GPU/TPU Hardware | Different chip batches may produce slightly different results |
| Batch Size | Processing tokens in different batch sizes affects computations |
| Context Window | Position embeddings change with context length |
| Parallel Processing | Distributed inference can introduce variability |

#### 4. **API & Provider Differences**

```
Same prompt → OpenAI GPT-4 → Output A
Same prompt → Azure GPT-4   → Output B (slightly different)
Same prompt → Local LLaMA   → Output C (significantly different)
```

### Temperature and Sampling

#### Understanding Temperature

Temperature scales the logits (pre-softmax scores) before sampling:

```
P(token) = exp(logit / T) / Σ exp(logit_i / T)

Where T = temperature
```

**Temperature Guide:**

| Use Case | Temperature | Reason |
|----------|-------------|--------|
| Code generation | 0.0 - 0.3 | Precision required |
| Data extraction | 0.0 - 0.1 | Consistency critical |
| Classification | 0.1 - 0.3 | Predictable outputs |
| Creative writing | 0.7 - 1.0 | Diversity desired |
| Brainstorming | 0.8 - 1.2 | Maximum creativity |

#### Practical Sampling Strategy

```python
def get_llm_params(use_case: str) -> dict:
    """Returns optimal parameters for different use cases."""
    
    params = {
        "code_generation": {
            "temperature": 0.1,
            "top_p": 0.95,
            "seed": 42  # For reproducibility
        },
        "classification": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42
        },
        "creative_writing": {
            "temperature": 0.8,
            "top_p": 0.9
            # No seed - embrace randomness
        },
        "data_extraction": {
            "temperature": 0.0,
            "top_p": 1.0,
            "response_format": {"type": "json_object"}
        }
    }
    
    return params.get(use_case, {"temperature": 0.7})
```

### Managing Non-Determinism

#### Strategy 1: Seed-Based Reproducibility

```python
import openai

def deterministic_completion(prompt: str, model: str = "gpt-4") -> str:
    """Get deterministic LLM output using seed."""
    response = openai.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        seed=42,  # Fixed seed for reproducibility
    )
    return response.choices[0].message.content
```

#### Strategy 2: Self-Consistency Sampling

```python
from collections import Counter
import openai

def self_consistent_answer(prompt: str, n_samples: int = 5) -> str:
    """Use majority voting for more reliable answers."""
    
    responses = []
    for _ in range(n_samples):
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7  # Allow variation
        )
        responses.append(response.choices[0].message.content.strip())
    
    # Return most common answer
    vote_counts = Counter(responses)
    return vote_counts.most_common(1)[0][0]
```

#### Strategy 3: Output Validation & Guardrails

```python
from pydantic import BaseModel, validator
import json

class ExtractedData(BaseModel):
    name: str
    age: int
    email: str
    
    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError('Invalid email')
        return v

def validated_extraction(text: str) -> ExtractedData:
    """Extract with validation and retry logic."""
    
    for attempt in range(3):
        try:
            response = openai.chat.completions.create(
                model="gpt-4",
                messages=[{
                    "role": "user",
                    "content": f"Extract data from: {text}"
                }],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            
            data = json.loads(response.choices[0].message.content)
            return ExtractedData(**data)
            
        except Exception as e:
            if attempt == 2:
                raise ValueError(f"Extraction failed: {e}")
            continue
```

### Testing Strategies

#### 1. Statistical Testing

```python
import numpy as np
from typing import List, Callable

def evaluate_stability(
    prompt: str,
    model_fn: Callable,
    n_trials: int = 10,
    similarity_threshold: float = 0.9
) -> dict:
    """
    Evaluate output stability across multiple runs.
    """
    outputs = [model_fn(prompt) for _ in range(n_trials)]
    
    # Calculate pairwise similarity (simplified)
    similarities = []
    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            # Use your preferred similarity metric
            sim = jaccard_similarity(outputs[i], outputs[j])
            similarities.append(sim)
    
    return {
        "mean_similarity": np.mean(similarities),
        "min_similarity": np.min(similarities),
        "std_similarity": np.std(similarities),
        "is_stable": np.mean(similarities) >= similarity_threshold,
        "unique_outputs": len(set(outputs))
    }

def jaccard_similarity(a: str, b: str) -> float:
    """Calculate Jaccard similarity between two strings."""
    set_a = set(a.split())
    set_b = set(b.split())
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0
```

#### 2. Regression Testing for LLMs

```python
import json
from dataclasses import dataclass

@dataclass
class TestCase:
    name: str
    prompt: str
    expected_patterns: List[str]  # Substrings that should appear
    forbidden_patterns: List[str]  # Substrings that shouldn't appear
    max_length: int = 500

def run_regression_tests(test_cases: List[TestCase], model_fn) -> dict:
    """Run regression tests against LLM outputs."""
    
    results = {"passed": 0, "failed": 0, "details": []}
    
    for test in test_cases:
        output = model_fn(test.prompt)
        
        # Check patterns
        passed = all(p in output for p in test.expected_patterns)
        passed &= all(p not in output for p in test.forbidden_patterns)
        passed &= len(output) <= test.max_length
        
        results["passed" if passed else "failed"] += 1
        results["details"].append({
            "test": test.name,
            "passed": passed,
            "output_preview": output[:100] + "..."
        })
    
    return results
```

---

## 2. FinOps for AI/ML

### What is FinOps?

**FinOps** (Financial Operations) is a cultural practice and framework that brings together technology, finance, and business to optimize cloud spending and maximize business value.

```
FinOps Principles:
┌─────────────────────────────────────────────────────────┐
│  1. Teams need to take ownership of their cloud usage   │
│  2. Decisions are driven by business value of cloud     │
│  3. Everyone takes accountability for their cloud usage │
│  4. Reports should be accessible and timely             │
│  5. Centralized team drives FinOps best practices       │
└─────────────────────────────────────────────────────────┘
```

### AI/ML Cost Drivers

#### 1. **Training Costs**

| Component | Cost Factor | Typical Range |
|-----------|-------------|---------------|
| GPU Compute | Per hour per GPU | $2-30/hour (A100/H100) |
| Storage | Dataset size + checkpoints | $0.10-0.20/GB/month |
| Network | Data transfer | $0.01-0.09/GB |
| Experimentation | Failed runs, hyperparameter tuning | 30-50% of total |

**Example Training Cost Calculation:**

```python
def estimate_training_cost(
    gpu_type: str,          # "a100", "h100", "v100"
    num_gpus: int,
    training_hours: float,
    storage_gb: float,
    failed_run_ratio: float = 0.3
) -> dict:
    """Estimate total training cost with overhead."""
    
    gpu_pricing = {
        "a100": 3.67,    # $/hour
        "h100": 8.50,
        "v100": 2.48,
        "t4": 0.35
    }
    
    gpu_cost = gpu_pricing.get(gpu_type, 3.0) * num_gpus * training_hours
    storage_cost = storage_gb * 0.12  # $0.12/GB/month, assume 1 month
    
    # Account for failed experiments
    total_cost = (gpu_cost + storage_cost) * (1 + failed_run_ratio)
    
    return {
        "gpu_cost": round(gpu_cost, 2),
        "storage_cost": round(storage_cost, 2),
        "total_with_overhead": round(total_cost, 2),
        "currency": "USD"
    }

# Example: Training GPT-3 scale model
# 1024 A100s for 30 days
estimate_training_cost("a100", 1024, 30 * 24, 10000)
# Output: ~$3.4M GPU cost alone
```

#### 2. **Inference Costs**

| Model Size | GPU Required | Cost per 1M Tokens |
|------------|--------------|-------------------|
| 7B params | 1x A10G | $0.20-0.50 |
| 13B params | 1x A100 | $0.40-1.00 |
| 70B params | 4x A100 | $2.00-5.00 |
| 175B+ params | 8x A100/H100 | $8.00-20.00 |

#### 3. **LLM API Costs (as of 2024)**

| Provider | Model | Input ($/1M tokens) | Output ($/1M tokens) |
|----------|-------|---------------------|----------------------|
| OpenAI | GPT-4o | $2.50 | $10.00 |
| OpenAI | GPT-4o-mini | $0.15 | $0.60 |
| Anthropic | Claude 3.5 Sonnet | $3.00 | $15.00 |
| Anthropic | Claude 3 Haiku | $0.25 | $1.25 |
| Google | Gemini 1.5 Pro | $3.50 | $10.50 |
| Google | Gemini 1.5 Flash | $0.35 | $0.53 |
| Cohere | Command R+ | $3.00 | $15.00 |

### Cost Optimization Strategies

#### 1. **Model Selection Strategy**

```python
class ModelRouter:
    """Route requests to appropriate model based on complexity."""
    
    MODEL_COSTS = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
        "claude-3-5-sonnet": {"input": 3.00, "output": 15.00}
    }
    
    def __init__(self):
        self.complexity_classifier = self._load_classifier()
    
    def route(self, prompt: str, task_type: str = None) -> str:
        """Select cheapest adequate model."""
        
        # Simple heuristics for routing
        if task_type == "simple_classification":
            return "gpt-4o-mini"
        
        if task_type == "code_generation":
            return "claude-3-5-sonnet"
        
        # Complexity-based routing
        complexity = self._estimate_complexity(prompt)
        
        if complexity < 0.3:
            return "gpt-4o-mini"  # $0.15/1M tokens
        elif complexity < 0.7:
            return "claude-3-haiku"  # $0.25/1M tokens
        else:
            return "gpt-4o"  # $2.50/1M tokens
    
    def _estimate_complexity(self, prompt: str) -> float:
        """Estimate prompt complexity (0-1 scale)."""
        factors = [
            len(prompt) / 4000,  # Length factor
            prompt.count("?") / 5,  # Question complexity
            1 if "code" in prompt.lower() else 0,
            1 if "analyze" in prompt.lower() else 0
        ]
        return min(sum(factors) / len(factors), 1.0)
```

#### 2. **Caching Strategy**

```python
import hashlib
import json
from functools import lru_cache
import redis

class LLMCache:
    """Multi-tier caching for LLM responses."""
    
    def __init__(self, redis_client=None):
        self.redis = redis_client
        self.local_cache = {}
        self.cache_hits = {"memory": 0, "redis": 0, "miss": 0}
    
    def _get_cache_key(self, model: str, prompt: str, params: dict) -> str:
        """Generate deterministic cache key."""
        cache_data = f"{model}:{prompt}:{json.dumps(params, sort_keys=True)}"
        return hashlib.sha256(cache_data.encode()).hexdigest()
    
    def get(self, model: str, prompt: str, params: dict):
        """Try to get cached response."""
        key = self._get_cache_key(model, prompt, params)
        
        # L1: Memory cache
        if key in self.local_cache:
            self.cache_hits["memory"] += 1
            return self.local_cache[key]
        
        # L2: Redis cache
        if self.redis:
            cached = self.redis.get(key)
            if cached:
                self.cache_hits["redis"] += 1
                return json.loads(cached)
        
        self.cache_hits["miss"] += 1
        return None
    
    def set(self, model: str, prompt: str, params: dict, response):
        """Cache response."""
        key = self._get_cache_key(model, prompt, params)
        
        # Store in memory (LRU)
        self.local_cache[key] = response
        
        # Store in Redis with TTL
        if self.redis:
            self.redis.setex(
                key,
                timedelta(hours=24),
                json.dumps(response)
            )
    
    def get_stats(self) -> dict:
        """Return cache statistics."""
        total = sum(self.cache_hits.values())
        if total == 0:
            return {"hit_rate": 0}
        
        hit_rate = (self.cache_hits["memory"] + self.cache_hits["redis"]) / total
        return {
            "hit_rate": round(hit_rate, 3),
            "hits": self.cache_hits,
            "total_requests": total,
            "estimated_savings": f"${self.cache_hits['redis'] * 0.002:.2f}"
        }
```

#### 3. **Batch Processing**

```python
from typing import List
import asyncio

class BatchProcessor:
    """Process LLM requests in batches for cost efficiency."""
    
    def __init__(self, batch_size: int = 10, max_wait_time: float = 1.0):
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self.pending_requests = []
        self.batch_lock = asyncio.Lock()
    
    async def submit(self, prompt: str) -> str:
        """Submit request to batch queue."""
        future = asyncio.Future()
        
        async with self.batch_lock:
            self.pending_requests.append({
                "prompt": prompt,
                "future": future
            })
            
            # Trigger batch if full
            if len(self.pending_requests) >= self.batch_size:
                await self._process_batch()
        
        # Wait for result
        return await future
    
    async def _process_batch(self):
        """Process accumulated batch."""
        if not self.pending_requests:
            return
        
        batch = self.pending_requests[:self.batch_size]
        self.pending_requests = self.pending_requests[self.batch_size:]
        
        # Single API call for batch
        prompts = [r["prompt"] for r in batch]
        responses = await self._call_llm_batch(prompts)
        
        # Resolve futures
        for request, response in zip(batch, responses):
            request["future"].set_result(response)
    
    async def _call_llm_batch(self, prompts: List[str]) -> List[str]:
        """Make batched LLM call."""
        # Implementation depends on provider
        # Many providers offer batch discounts (10-50% off)
        pass
```

#### 4. **Quantization & Model Compression**

| Precision | Memory Reduction | Speedup | Quality Impact |
|-----------|------------------|---------|----------------|
| FP32 (baseline) | 1x | 1x | None |
| FP16 | 0.5x | 1.5-2x | Minimal |
| INT8 | 0.25x | 2-4x | Slight |
| INT4 (GPTQ) | 0.125x | 3-8x | Moderate |

```python
# Example: Using quantized models with transformers
def load_quantized_model(model_name: str):
    """Load INT8 quantized model for cost-efficient inference."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    
    quantization_config = BitsAndBytesConfig(
        load_in_8bit=True,  # or load_in_4bit=True
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto"
    )
    
    return model
```

### LLM Cost Management

#### Cost Tracking Dashboard

```python
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict

@dataclass
class LLMUsage:
    timestamp: datetime
    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    endpoint: str

class CostTracker:
    """Track and analyze LLM usage costs."""
    
    PRICING = {
        "gpt-4o": {"input": 2.50/1_000_000, "output": 10.00/1_000_000},
        "gpt-4o-mini": {"input": 0.15/1_000_000, "output": 0.60/1_000_000},
        "claude-3-5-sonnet": {"input": 3.00/1_000_000, "output": 15.00/1_000_000}
    }
    
    def __init__(self):
        self.usage_log: List[LLMUsage] = []
    
    def log_request(self, model: str, input_tokens: int, output_tokens: int, endpoint: str):
        """Log an LLM request."""
        pricing = self.PRICING.get(model, {"input": 0, "output": 0})
        cost = (input_tokens * pricing["input"] + 
                output_tokens * pricing["output"])
        
        usage = LLMUsage(
            timestamp=datetime.now(),
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            endpoint=endpoint
        )
        
        self.usage_log.append(usage)
        return cost
    
    def get_daily_summary(self) -> dict:
        """Get daily cost breakdown."""
        daily_costs = defaultdict(lambda: {"cost": 0, "requests": 0, "tokens": 0})
        
        for usage in self.usage_log:
            day = usage.timestamp.date()
            daily_costs[day]["cost"] += usage.cost
            daily_costs[day]["requests"] += 1
            daily_costs[day]["tokens"] += usage.input_tokens + usage.output_tokens
        
        return dict(daily_costs)
    
    def get_model_breakdown(self) -> dict:
        """Get cost breakdown by model."""
        model_costs = defaultdict(lambda: {"cost": 0, "requests": 0})
        
        for usage in self.usage_log:
            model_costs[usage.model]["cost"] += usage.cost
            model_costs[usage.model]["requests"] += 1
        
        return dict(model_costs)
    
    def get_cost_projections(self, days: int = 30) -> dict:
        """Project monthly costs based on current usage."""
        recent_usage = [
            u for u in self.usage_log 
            if (datetime.now() - u.timestamp).days <= 7
        ]
        
        weekly_cost = sum(u.cost for u in recent_usage)
        daily_avg = weekly_cost / 7
        
        return {
            "daily_average": round(daily_avg, 2),
            "projected_monthly": round(daily_avg * 30, 2),
            "projected_annual": round(daily_avg * 365, 2),
            "confidence": "high" if len(recent_usage) > 100 else "medium"
        }
    
    def generate_alert(self, threshold: float = 100.0) -> Optional[str]:
        """Generate alert if costs exceed threshold."""
        today_cost = sum(
            u.cost for u in self.usage_log
            if u.timestamp.date() == datetime.now().date()
        )
        
        if today_cost > threshold:
            return f"ALERT: Daily cost ${today_cost:.2f} exceeds threshold ${threshold:.2f}"
        return None
```

### Tools & Best Practices

#### Recommended FinOps Tools

| Category | Tool | Purpose |
|----------|------|---------|
| Cloud Cost | CloudHealth, Kubecost | Kubernetes cost allocation |
| Cloud Cost | Vantage, CloudZero | Multi-cloud cost management |
| LLM Specific | Helicone, LangSmith | LLM observability & cost tracking |
| LLM Specific | OpenLLMetry, PromptLayer | Prompt management & analytics |
| Budgeting | AWS Budgets, Azure Cost Management | Alerting & budgets |

#### FinOps Checklist for AI/ML Teams

```markdown
## Daily
- [ ] Review yesterday's LLM API costs
- [ ] Check for anomaly spikes
- [ ] Verify caching is working

## Weekly
- [ ] Analyze model usage patterns
- [ ] Identify optimization opportunities
- [ ] Review failed/retried requests
- [ ] Update cost projections

## Monthly
- [ ] Comprehensive cost review
- [ ] Model performance vs cost analysis
- [ ] Rightsizing recommendations
- [ ] Budget variance analysis

## Quarterly
- [ ] Architecture cost optimization
- [ ] Reserved capacity planning
- [ ] Multi-cloud cost comparison
- [ ] Team cost allocation review
```

---

## 3. Integration: Cost-Aware LLM Operations

### Combining Determinism Control with Cost Management

```python
class CostAwareLLMClient:
    """
    LLM client that balances determinism requirements with cost optimization.
    """
    
    def __init__(self):
        self.cache = LLMCache()
        self.cost_tracker = CostTracker()
        self.model_router = ModelRouter()
    
    async def complete(
        self,
        prompt: str,
        require_deterministic: bool = False,
        max_cost: Optional[float] = None,
        task_type: str = None
    ) -> dict:
        """
        Get completion with cost and determinism controls.
        
        Args:
            prompt: Input prompt
            require_deterministic: If True, use temp=0 and caching
            max_cost: Maximum acceptable cost for this request
            task_type: Category for model routing
        """
        # Select model based on task and cost constraints
        model = self.model_router.route(prompt, task_type)
        
        # Build parameters
        params = {"temperature": 0.0 if require_deterministic else 0.7}
        if require_deterministic:
            params["seed"] = 42
        
        # Check cache (especially valuable for deterministic requests)
        cached = self.cache.get(model, prompt, params)
        if cached:
            return {
                "content": cached,
                "cost": 0,
                "cached": True,
                "model": model
            }
        
        # Estimate cost before calling
        estimated_input = len(prompt.split()) * 1.3  # Rough token estimate
        estimated_cost = self._estimate_cost(model, estimated_input, 500)
        
        if max_cost and estimated_cost > max_cost:
            # Fall back to cheaper model
            model = self._get_cheaper_model(model)
        
        # Make API call
        response = await self._call_api(model, prompt, params)
        
        # Track actual cost
        actual_cost = self.cost_tracker.log_request(
            model=model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            endpoint="chat.completions"
        )
        
        # Cache if deterministic
        if require_deterministic:
            self.cache.set(model, prompt, params, response.content)
        
        return {
            "content": response.content,
            "cost": actual_cost,
            "cached": False,
            "model": model
        }
    
    def _estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimate request cost."""
        pricing = self.cost_tracker.PRICING.get(model, {"input": 0, "output": 0})
        return input_tokens * pricing["input"] + output_tokens * pricing["output"]
    
    def _get_cheaper_model(self, current_model: str) -> str:
        """Get next cheaper alternative."""
        cost_ranking = [
            "gpt-4o-mini",      # Cheapest
            "claude-3-haiku",
            "gpt-4o",
            "claude-3-5-sonnet" # Most expensive
        ]
        
        try:
            idx = cost_ranking.index(current_model)
            return cost_ranking[max(0, idx - 1)]
        except ValueError:
            return "gpt-4o-mini"
    
    def get_report(self) -> dict:
        """Generate comprehensive usage report."""
        return {
            "costs": self.cost_tracker.get_cost_projections(),
            "cache_stats": self.cache.get_stats(),
            "model_breakdown": self.cost_tracker.get_model_breakdown(),
            "alerts": [
                self.cost_tracker.generate_alert(threshold=50),
                self.cost_tracker.generate_alert(threshold=100)
            ]
        }
```

---

## 4. References & Resources

### LLM Determinism

1. **Papers**
   - "Language Models are Few-Shot Learners" (Brown et al., 2020)
   - "On the Reproducibility of Neural Network Models" 
   - "Temperature Scaling in Neural Networks"

2. **Documentation**
   - [OpenAI API Reference - Seed Parameter](https://platform.openai.com/docs/api-reference/chat/create#chat-create-seed)
   - [Anthropic API Documentation](https://docs.anthropic.com/)

3. **Tools**
   - [PromptLayer](https://promptlayer.com/) - Prompt versioning & reproducibility
   - [LangSmith](https://smith.langchain.com/) - LLM observability

### FinOps

1. **Framework**
   - [FinOps Foundation](https://www.finops.org/)
   - [FinOps Framework](https://www.finops.org/framework/)

2. **Cloud Pricing**
   - [AWS Pricing Calculator](https://calculator.aws/)
   - [Google Cloud Pricing](https://cloud.google.com/pricing)
   - [Azure Pricing Calculator](https://azure.microsoft.com/en-us/pricing/calculator/)

3. **LLM Cost Tools**
   - [Helicone](https://www.helicone.ai/)
   - [Vantage](https://www.vantage.sh/)
   - [Kubecost](https://www.kubecost.com/)

---

## Quick Reference Card

```
┌─────────────────────────────────────────────────────────────────┐
│                    LLM DETERMINISM CHEAT SHEET                  │
├─────────────────────────────────────────────────────────────────┤
│ For Deterministic Output:                                       │
│   • temperature = 0.0                                           │
│   • Set seed parameter (if supported)                           │
│   • Use JSON mode for structured output                         │
│   • Implement response caching                                  │
│                                                                 │
│ For Creative Output:                                            │
│   • temperature = 0.7-1.0                                       │
│   • Use top_p sampling                                          │
│   • Accept variability as feature                               │
│                                                                 │
│ Testing Non-Deterministic Systems:                              │
│   • Run multiple trials                                         │
│   • Use statistical assertions                                  │
│   • Test for patterns, not exact matches                        │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                     FINOPS QUICK RULES                          │
├─────────────────────────────────────────────────────────────────┤
│ 1. ALWAYS set budget alerts (daily/weekly/monthly)              │
│ 2. Use caching for repeated queries (can save 30-50%)           │
│ 3. Route simple tasks to cheaper models                         │
│ 4. Batch requests when possible (10-50% discount)               │
│ 5. Monitor token usage, not just request count                  │
│ 6. Quantize models for inference (4x cost reduction)            │
│ 7. Use spot instances for training (up to 90% savings)          │
│ 8. Track costs per project/team for accountability              │
└─────────────────────────────────────────────────────────────────┘
```

---

*Last Updated: April 2025*

*Contributions welcome! Please submit issues and pull requests.*
