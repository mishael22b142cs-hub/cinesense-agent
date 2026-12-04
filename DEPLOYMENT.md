# Deploying CineSense Agent to AWS (App Runner + ECR)

Run every command below yourself, in your own terminal, after `aws configure` with
your own credentials. I never see or touch your AWS keys — paste in the real values
where you see `<...>`.

**Cost warning:** App Runner bills by the hour while the service is running, even if
idle (roughly a few dollars a month at the smallest size, more if you leave it running
long-term). Set a [billing alarm](https://console.aws.amazon.com/billing/home#/budgets)
before you start, and run the cleanup commands at the bottom when you're done demoing it.

## 0. Prerequisites

- [Install the AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) (not currently installed on this machine).
- Create an IAM user for this (don't use your root account):
  AWS Console → IAM → Users → Create user → attach policies
  `AmazonEC2ContainerRegistryFullAccess` and `AWSAppRunnerFullAccess` → create an
  access key for it (CLI use case).
- `aws configure` with that user's access key, secret key, and a region (e.g. `ap-south-1` for Mumbai).
- A GitHub repo for this project (push `cinesense-agent/` to it — see step 3).

## 1. Create the ECR repository (one-time)

```bash
aws ecr create-repository --repository-name cinesense-agent --region <your-region>
```

Note the `repositoryUri` it prints back, e.g. `<account-id>.dkr.ecr.<region>.amazonaws.com/cinesense-agent`.

## 2. Add GitHub Actions secrets

In your GitHub repo: Settings → Secrets and variables → Actions → New repository secret.
Add all three:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION` (e.g. `ap-south-1`)

`.github/workflows/deploy.yml` (already in this repo) builds the Docker image and pushes
it to ECR on every push to `main`.

## 3. Push this repo to GitHub

```bash
cd cinesense-agent
git init
git add .
git commit -m "Add vector-search RAG, PyTorch rating model, Docker/CI-CD deploy"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

Watch the "Actions" tab on GitHub — it should build and push `cinesense-agent:latest` to ECR.
Make sure `models/` (built via `colab_build_models.ipynb`) is committed, or add a build step
that downloads it — the API container needs those files to start.

## 4. Create an IAM role App Runner can use to pull from ECR

```bash
aws iam create-role --role-name AppRunnerECRAccessRole \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "build.apprunner.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

aws iam attach-role-policy --role-name AppRunnerECRAccessRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess
```

## 5. Create the App Runner service

```bash
aws apprunner create-service \
  --service-name cinesense-agent \
  --region <your-region> \
  --source-configuration '{
    "ImageRepository": {
      "ImageIdentifier": "<account-id>.dkr.ecr.<region>.amazonaws.com/cinesense-agent:latest",
      "ImageRepositoryType": "ECR",
      "ImageConfiguration": {
        "Port": "8000",
        "RuntimeEnvironmentVariables": {"GROQ_API_KEY": "<your-real-groq-key>"}
      }
    },
    "AutoDeploymentsEnabled": true,
    "AuthenticationConfiguration": {"AccessRoleArn": "arn:aws:iam::<account-id>:role/AppRunnerECRAccessRole"}
  }' \
  --instance-configuration '{"Cpu": "0.25 vCPU", "Memory": "0.5 GB"}'
```

This prints a `ServiceUrl`. After a few minutes (status `RUNNING`):

```bash
curl -X POST https://<service-url>/ask -H "Content-Type: application/json" \
  -d '{"question": "Recommend 3 movies like The Dark Knight."}'
```

`AutoDeploymentsEnabled: true` means every future push to `main` (which pushes a new
`:latest` image via the GitHub Action) automatically redeploys the service — real CI/CD,
not just a one-off deploy.

## Cleanup (stop paying for it)

```bash
aws apprunner list-services --region <your-region>   # get the ServiceArn
aws apprunner delete-service --service-arn <service-arn> --region <your-region>
aws ecr delete-repository --repository-name cinesense-agent --region <your-region> --force
```
