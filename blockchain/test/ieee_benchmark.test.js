const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("CancerRecords IEEE Benchmark & Tamper Tests", function () {
  let contract, owner, unauthorized;
  const sampleImageHash = ethers.sha256(ethers.toUtf8Bytes("authentic-lesion-image-bytes"));
  const tamperedImageHash = ethers.sha256(ethers.toUtf8Bytes("1-pixel-modified-image-bytes"));
  const sampleCID = "QmTestCID123456789";

  before(async function () {
    [owner, unauthorized] = await ethers.getSigners();
    const Factory = await ethers.getContractFactory("CancerRecords");
    contract = await Factory.deploy();
    await contract.waitForDeployment();
  });

  it("1. Measures gas used for addRecord", async function () {
    const tx = await contract.addRecord(sampleImageHash, "Malignant", 6244, sampleCID);
    const receipt = await tx.wait();
    console.log("addRecord Gas Used:", receipt.gasUsed.toString());
    expect(receipt.status).to.equal(1);
  });

  it("2. Authentic image + authentic record -> VALID", async function () {
    const start = performance.now();
    const isValid = await contract.verifyRecord(1, sampleImageHash);
    const elapsed = (performance.now() - start).toFixed(2);
    console.log(`verifyRecord (Valid) Time: ${elapsed} ms`);
    expect(isValid).to.equal(true);
  });

  it("3. 1-pixel modified image -> TAMPERED (false)", async function () {
    const isValid = await contract.verifyRecord(1, tamperedImageHash);
    console.log("Tampered Image Result:", isValid);
    expect(isValid).to.equal(false);
  });

  it("4. Non-existent record ID -> REVERTED", async function () {
    await expect(contract.verifyRecord(999, sampleImageHash))
      .to.be.revertedWith("Record does not exist");
  });
});
