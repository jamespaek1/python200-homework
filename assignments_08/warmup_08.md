# Week 8 Warmup: Cloud Computing

## Part 1: Cloud Concepts

### Cloud Concepts Question 1

Cloud computing uses a pay-as-you-go model: instead of purchasing and
maintaining physical servers, I rent resources such as processing power and
storage and pay for what I use. Owning servers requires an upfront investment
and ongoing maintenance even when the equipment is sitting idle.

### Cloud Concepts Question 2

Vertical scaling means making one machine more powerful by adding resources
such as RAM, CPU, or a better GPU. I would use it when a database or training
job needs faster hardware or more memory but still needs to run on one machine.

Horizontal scaling means adding more machines and dividing the work among
them. I would use it when a web service needs several instances to share a
large or unpredictable traffic load.

- **Viral web app:** This calls for horizontal scaling because more application
  instances can share the sudden increase from 1,000 to 100,000 users.
- **Slow model training:** This calls for vertical scaling because the data
  scientist wants to replace the current machine with one that has a faster GPU
  and more RAM.
- **Larger file pipeline:** This calls for horizontal scaling because the
  10,000 independent files can be divided among multiple workers.

### Cloud Concepts Question 3

#### Classifications

- **Gmail — SaaS:** Gmail is a finished application that I use while Google
  manages the software and infrastructure.
- **Azure Virtual Machines — IaaS:** Azure supplies a virtual machine, but I
  manage its operating system, installed software, security, and configuration.
- **AWS S3 — IaaS:** S3 supplies fundamental storage infrastructure while I
  decide how my objects are organized, protected, and used by my application.
- **GitHub Codespaces — PaaS:** GitHub manages the hosted development platform
  while I supply the repository, code, and project configuration.
- **Snowflake — SaaS:** Snowflake is a managed analytics product in which I work
  with data and queries without maintaining its underlying servers.
- **Supabase — BaaS:** Supabase provides prebuilt backend features such as a
  PostgreSQL database, authentication, storage, and APIs.

#### Service model definitions

- **IaaS** provides basic computing infrastructure such as virtual machines,
  networks, and storage. With an Azure Virtual Machine, I am responsible for the
  operating system, updates, security configuration, installed software, and my
  application.
- **PaaS** provides a managed environment where I deploy my own code. With
  GitHub Codespaces, I manage my code and development configuration while
  GitHub manages the hosted machine and supporting platform.
- **SaaS** is a complete application that I simply use. With Gmail, I mainly
  manage my account, settings, and data while Google runs and updates the whole
  application.

### Cloud Concepts Question 4

A managed data platform such as Databricks or Snowflake is a data-focused layer
that preconfigures much of the underlying cloud infrastructure. Compared with
assembling compute, storage, and networking directly in AWS or GCP, I gain
faster setup, integrated analytics tools, and less operational work. In return,
I give up some control and flexibility, may pay more, and can become more
dependent on that platform.

### Cloud Concepts Question 5

The cloud is probably not the best choice when the data and workload fit
comfortably on one local machine, since local processing may be faster and
cheaper. It can also be the wrong starting point for an early prototype when
cloud setup and its learning curve add more complexity than the project needs.

## Part 2: Cloud Landscape

### Cloud Landscape Question 1

- **Amazon Web Services (AWS):** Its main strength is the broadest cloud service
  catalog, making it common among startups, large enterprises, and nonprofits
  with engineering teams.
- **Google Cloud Platform (GCP):** Its main strength is large-scale data
  analytics and machine learning, so it is a strong fit for organizations
  building data-heavy or ML systems.
- **Microsoft Azure:** Its main strength is integration with Windows, Active
  Directory, and Microsoft 365, making it especially common in enterprises,
  government agencies, and organizations already using Microsoft products.

### Cloud Landscape Question 2

The course switched from Azure to Supabase for three practical reasons:

1. **Access:** Azure's tenant invitations and organizational configuration could
   delay students, while Supabase supports quick self-registration and provides
   a sufficient free tier.
2. **Learning value:** Supabase stores structured information in PostgreSQL
   tables, which teaches more transferable database skills than storing opaque
   files in Azure Blob Storage.
3. **Pipeline coherence:** The raw and enriched stages map cleanly to two
   related Supabase tables, making each pipeline stage easier to query, inspect,
   and debug.

This suggests that I should evaluate a cloud tool by how easily the team can
access it, how well its data model matches the project, how easy it is to debug,
and whether the skills transfer elsewhere. The largest provider is not
automatically the best tool for a particular project.

### Cloud Landscape Question 3

1. Storing 10 TB of images is **object storage**; AWS S3 can store each file
   under a key and make it available to authorized clients from any machine.
2. Running a four-hour GPU training job is an **ML platform** workload; an AWS
   SageMaker training job can provision a GPU for the run and stop afterward.
3. Hosting an automatically scaling web API is **serverless compute**; AWS
   Lambda can run the API code on demand and scale with incoming requests.
4. Sending structured data to a language model is an **LLM API** use case;
   Azure OpenAI Service can accept the structured prompt and return generated
   text.

### Cloud Landscape Question 4

I would build a weather-based running assistant. An AWS Lambda function would
fetch weather data, Supabase would store the structured history in its managed
relational database, and Azure OpenAI Service would generate a short daily
recommendation.

Consolidating the stack with one provider could simplify billing, permissions,
networking, monitoring, and team training. However, I would give up some of the
simplicity or specialized features of the products chosen for each task, and I
would increase my dependence on a single vendor.
