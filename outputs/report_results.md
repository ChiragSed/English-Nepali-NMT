# Generated experimental results

## Held-out test metrics

| Model | Validation BLEU | Test BLEU | Test chrF++ | Exact match (%) | Mean output tokens |
|---|---:|---:|---:|---:|---:|
| rnn | 1.38 | 0.46 | 8.29 | 0.00 | 6.00 |
| seq2seq | 8.90 | 9.79 | 23.88 | 1.42 | 5.82 |
| additive | 15.72 | 20.52 | 33.32 | 5.67 | 5.83 |
| multiplicative | 12.77 | 17.28 | 30.38 | 3.19 | 5.81 |

## Test BLEU by source length

| Model | 1–4 | 5–8 | 9+ |
|---|---:|---:|---:|
| rnn | 0.73 | 0.62 | 0.65 |
| seq2seq | 16.64 | 9.58 | 9.14 |
| additive | 20.38 | 19.37 | 21.26 |
| multiplicative | 23.25 | 15.66 | 17.89 |

## Qualitative examples

### Example 1
Source: I have heard nothing from him yet .
Reference: मैले अहिलेसम्म उहाँबाट केही पनि सुनेको छैन ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: मैले एउटा एउटा किताब किनें फेला पारे ।
additive: मैले उसलाई केही गरेको छैन ।
multiplicative: मैले उसलाई भन्नु पर्छ ।

### Example 2
Source: Tom said that he had a lot of money .
Reference: टमले भने कि उनीसँग धेरै पैसा छ ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: टमले भने कि उनले त्यो गर्न ।
additive: टमले सधैं धेरै पैसा थियो ।
multiplicative: टमले भने कि उनी त्यो गर्न ।

### Example 3
Source: Phoenix is the capital of Arizona .
Reference: फिनिक्स एरिजोना को राजधानी हो ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: कीभ युक्रेनको राजधानी हो ।
additive: लन्डन इङ्गल्याण्ड को राजधानी हो ।
multiplicative: मेरो जापानको राजधानी हो ।

### Example 4
Source: I knew that Tom was in his room reading .
Reference: मलाई थाहा थियो कि टम आफ्नो कोठामा पढिरहेको थियो ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: मलाई लाग्छ कि टम उचाइबाट थियो ।
additive: मलाई थाहा थियो कि टम उचाइबाट थियो ।
multiplicative: म टम कि टम उचाइबाट डराउँछन् ।

### Example 5
Source: Tom isn ' t here . Do you know where he is ?
Reference: टम यहाँ छैन । ऊ कहाँ छ थाहा छ ?
rnn: म धेरै भोक लागेको छ ।
seq2seq: टम यहाँ वरिपरिबाट , हैन ?
additive: तपाईंले थाहा छ कि टम कहाँ छ ?
multiplicative: टम ईर्ष्यालु कि ऊ जान्छ छ ?

### Example 6
Source: It ' s colder today than yesterday .
Reference: हिजो भन्दा आज चिसो बढेको छ ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: त्यहाँ दुर्घटना भएको छ । ।
additive: आज मेरो लागि धेरै रमाइलो हुन्छ ।
multiplicative: यो समस्या निम्त्याइरहेको छ ।

### Example 7
Source: I danced all night long .
Reference: म रातभरि नाचिरहेँ ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: कृपया यसलाई दोहोर्याउनुहोस् । ।
additive: मैले हिजो उनलाई भेटे ।
multiplicative: म सबै पढ्छु ।

### Example 8
Source: Tom is a very charismatic man .
Reference: टम एक धेरै आकर्षक मानिस हो ।
rnn: म धेरै भोक लागेको छ ।
seq2seq: टम धेरै धेरै धनी छ ।
additive: टम धेरै प्रतिभाशाली युवा निर्देशक हुन् ।
multiplicative: टम धेरै भोकाएको युवा निर्देशक हुन् ।
