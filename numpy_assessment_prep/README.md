# NumPy Debugging Assessment Preparation

Comprehensive preparation materials for technical assessments focused on NumPy debugging.

## Assessment Overview

- **Format**: Fix bugs in existing code to make unit tests pass
- **Time Limit**: 60 minutes
- **Framework**: unittest
- **Scoring**: Finishing early adds bonus points; you don't need to pass ALL tests to advance

## Materials Included

| Notebook | Description | Recommended Time |
|----------|-------------|------------------|
| 01_numpy_fundamentals.ipynb | Core NumPy functions with debugging focus | 45-60 min |
| 02_broadcasting_and_shapes.ipynb | Array broadcasting rules and shape manipulation | 30-45 min |
| 03_dtype_and_precision.ipynb | Data types and floating point precision issues | 30 min |
| 04_common_bug_patterns.ipynb | 15 realistic buggy functions to practice fixing | 60-90 min |
| 05_mock_assessment.ipynb | Simulated 60-minute timed assessment | 60 min |
| 06_debugging_reference.ipynb | Quick reference cheat sheet | Reference |

## Recommended Study Order

1. **First Pass (Core Knowledge)**:
   - 01_numpy_fundamentals.ipynb
   - 02_broadcasting_and_shapes.ipynb
   - 03_dtype_and_precision.ipynb

2. **Practice (Apply Knowledge)**:
   - 04_common_bug_patterns.ipynb

3. **Simulate (Test Readiness)**:
   - 05_mock_assessment.ipynb

4. **Keep Open During Practice**:
   - 06_debugging_reference.ipynb

## Running the Mock Assessment

```bash
cd numpy_assessment_prep/mock_assessment

# Run all tests (initially all should fail)
python -m unittest discover -v

# Run specific test file
python -m unittest tests.test_array_ops -v
python -m unittest tests.test_statistics -v

# With pytest (cleaner output)
pytest tests/ -v --tb=short
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

## Tips for the Real Assessment

### Before You Start
- Read ALL test cases first - they are your specification
- Identify which tests look easiest to fix
- Note any patterns in the test assertions

### During the Assessment
- Run tests early and often (`python -m unittest discover -v`)
- Start with the easiest bugs - quick wins build momentum
- Focus on ROOT CAUSE, not symptoms
- Print shapes and dtypes liberally when debugging

### Common Root Causes (80% of bugs)
1. Shape mismatches (missing `keepdims=True`)
2. Tuple unpacking (`np.nonzero` returns tuple)
3. Off-by-one (`minlength`, `randint` upper bound)
4. Dtype issues (int vs float, overflow)
5. Axis confusion (0=down rows, 1=across columns)

### Time Management
- Don't get stuck - if a bug takes >10 min, move on
- You don't need 100% to advance
- Finishing early earns bonus points

## Required Knowledge Areas

### Python
- Classes and methods
- List comprehensions
- Recursion
- `collections.namedtuple`

### NumPy Functions
- `np.array` - creation and dtype
- `np.min`, `np.max`, `np.sum` - reductions with axis
- `np.bincount` - counting with minlength
- `np.nonzero` - finding non-zero indices
- `np.where` - conditional selection
- `np.random.RandomState` - reproducible randomness

### Critical Concepts
- Array broadcasting rules
- Floating point precision (`np.isclose`, `np.allclose`)
- Integer overflow in reductions
